from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from pydantic import BaseModel
from unsloth import FastLanguageModel
from vllm import SamplingParams
from ddgs import DDGS
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import torch
import re

app = FastAPI()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model once at startup
print("Loading model...")
max_seq_length = 2048
lora_rank = 32

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen2.5-7B-bnb-4bit",
    max_seq_length=max_seq_length,
    load_in_4bit=True,
    fast_inference=True,
    max_lora_rank=lora_rank,
    gpu_memory_utilization=0.9,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=lora_rank,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha=lora_rank * 2,
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)

# Chat template
reasoning_start = "<start_working_out>"
reasoning_end = "<end_working_out>"
solution_start = "<SOLUTION>"
solution_end = "</SOLUTION>"

system_prompt = f"""You are given a problem.
Think about the problem and provide your working out.
Place it between {reasoning_start} and {reasoning_end}.
Then, provide your solution between {solution_start}{solution_end}"""

chat_template = \
"{% if messages[0]['role'] == 'system' %}"\
"{{ messages[0]['content'] + eos_token }}"\
"{% set loop_messages = messages[1:] %}"\
"{% else %}"\
"{{ '{system_prompt}' + eos_token }}"\
"{% set loop_messages = messages %}"\
"{% endif %}"\
"{% for message in loop_messages %}"\
"{% if message['role'] == 'user' %}"\
"{{ message['content'] }}"\
"{% elif message['role'] == 'assistant' %}"\
"{{ message['content'] + eos_token }}"\
"{% endif %}"\
"{% endfor %}"\
"{% if add_generation_prompt %}{{ '{reasoning_start}' }}"\
"{% endif %}"

chat_template = chat_template\
    .replace("'{system_prompt}'", f"'{system_prompt}'")\
    .replace("'{reasoning_start}'", f"'{reasoning_start}'")

tokenizer.chat_template = chat_template

# RAG setup
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

def rag_search(query, num_results=20, top_k=5):
    try:
        results = DDGS().text(query, max_results=num_results)
        results = list(results)
    except Exception as e:
        return None, []
    
    if not results:
        return None, []

    documents, meta = [], []
    for r in results:
        title = r.get('title', '')
        snippet = r.get('body', '')
        link = r.get('href', '')
        documents.append(f"{title}. {snippet}")
        meta.append({"title": title, "link": link})

    doc_embeddings = embedding_model.encode(documents)
    query_embedding = embedding_model.encode(query)
    similarities = cosine_similarity([query_embedding], doc_embeddings)[0]
    top_k_indices = similarities.argsort()[-top_k:][::-1]
    
    top_docs = [documents[i] for i in top_k_indices]
    context = "\n\n".join(top_docs)
    return context, [meta[i] for i in top_k_indices]

print("✅ Model loaded successfully")

# Request model
class QueryRequest(BaseModel):
    query: str
    mode: str  # "chat", "reasoning", "search"

@app.post("/generate")
async def generate(request: QueryRequest):
    try:
        query = request.query
        mode = request.mode
        
        # Select LoRA
        if mode == "chat":
            lora_path = "./models/sft_alpaca_model"
            show_reasoning = False
        elif mode == "reasoning":
            lora_path = "./models/grpo_alpaca_model"
            show_reasoning = True
        elif mode == "search":
            lora_path = "./models/grpo_alpaca_model"
            show_reasoning = True


            # Run RAG
            context, sources = rag_search(query)
            if context:
                query = f"{query}\n\nRelevant Information:\n{context[:1500]}"
        else:
            raise HTTPException(status_code=400, detail="Invalid mode")
        
        # Generate
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ]
        
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        sampling_params = SamplingParams(
            temperature=0.7,
            max_tokens=512,
            stop=[tokenizer.eos_token, solution_end]
        )
        
        response = model.fast_generate(
            [text],
            sampling_params=sampling_params,
            lora_request=model.load_lora(lora_path),
        )[0].outputs[0].text
        
        # Parse response
        reasoning = None
        answer = response
        
        if show_reasoning:
            reasoning_match = re.search(rf"{reasoning_start}(.+?){reasoning_end}", response, re.DOTALL | re.IGNORECASE)
            answer_match = re.search(rf"{solution_start}(.+?){solution_end}", response, re.DOTALL | re.IGNORECASE)
            
            if reasoning_match:
                reasoning = reasoning_match.group(1).strip()
            if answer_match:
                answer = answer_match.group(1).strip()
        
        result = {
            "answer": answer,
            "reasoning": reasoning,
            "sources": sources if mode == "search" and context else []
        }
        
        return result
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/health")
async def health():
    return {"status": "AI Model API Running", "modes": ["chat", "reasoning", "search"]}

# Serve frontend as static at root
frontend_dir = Path(__file__).resolve().parents[1] / "frontend"
app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

