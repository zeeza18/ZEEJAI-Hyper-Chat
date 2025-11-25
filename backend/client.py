import requests
import json

API_URL = "http://localhost:8000"

def test_memory_example():
    """
    Example: Your biryani use case
    Prompt 1: what is biryani, how to make it
    Prompt 2: how to make dal makhani and paneer makhani?
    Prompt 3: which is better (compares all previously discussed dishes)
    """
    
    print("=" * 80)
    print("TESTING MEMORY ACROSS ALL 3 MODES")
    print("=" * 80)
    
    # Test each mode with the same conversation
    modes = ["chat", "reasoning", "search"]
    conversations = {}
    
    for mode in modes:
        print(f"\n{'='*80}")
        print(f"MODE: {mode.upper()}")
        print(f"{'='*80}\n")
        
        # Prompt 1: Ask about biryani
        print("🔹 PROMPT 1: What is biryani, how to make it?")
        response1 = requests.post(f"{API_URL}/generate", json={
            "query": "What is biryani and how do you make it?",
            "mode": mode
        })
        data1 = response1.json()
        conversations[mode] = data1["conversation_id"]
        
        print(f"Answer: {data1['answer'][:300]}...")
        if data1.get('reasoning'):
            print(f"Reasoning: {data1['reasoning'][:200]}...")
        print(f"Conversation ID: {data1['conversation_id']}")
        print(f"Messages: {data1['message_count']}")
        
        # Prompt 2: Ask about dal makhani and paneer
        print("\n🔹 PROMPT 2: How to make dal makhani and paneer makhani?")
        response2 = requests.post(f"{API_URL}/generate", json={
            "query": "How do you make dal makhani and paneer makhani?",
            "mode": mode,
            "conversation_id": conversations[mode]
        })
        data2 = response2.json()
        
        print(f"Answer: {data2['answer'][:300]}...")
        if data2.get('reasoning'):
            print(f"Reasoning: {data2['reasoning'][:200]}...")
        print(f"Messages: {data2['message_count']}")
        
        # Prompt 3: Compare all dishes (uses memory!)
        print("\n🔹 PROMPT 3: Which is better? (Uses memory of all previous dishes)")
        response3 = requests.post(f"{API_URL}/generate", json={
            "query": "Which is better among all the dishes we discussed?",
            "mode": mode,
            "conversation_id": conversations[mode]
        })
        data3 = response3.json()
        
        print(f"Answer: {data3['answer']}")
        if data3.get('reasoning'):
            print(f"Reasoning: {data3['reasoning']}")
        print(f"Messages: {data3['message_count']}")
        
        # Get full conversation history
        print("\n📜 Full Conversation History:")
        history = requests.get(f"{API_URL}/conversation/{conversations[mode]}")
        conv_data = history.json()
        for i, msg in enumerate(conv_data['messages']):
            print(f"  [{msg['role']}]: {msg['content'][:100]}...")
        
        print(f"\n✅ {mode.upper()} mode completed\n")

def test_cross_conversation_comparison():
    """
    Advanced test: Compare responses across all three modes
    """
    print("\n" + "="*80)
    print("CROSS-MODE COMPARISON TEST")
    print("="*80 + "\n")
    
    query = "Explain quantum entanglement"
    results = {}
    
    for mode in ["chat", "reasoning", "search"]:
        response = requests.post(f"{API_URL}/generate", json={
            "query": query,
            "mode": mode
        })
        results[mode] = response.json()
        print(f"{mode.upper()}: {results[mode]['answer'][:200]}...\n")

def test_memory_limits():
    """Test max_history parameter"""
    print("\n" + "="*80)
    print("TESTING MEMORY LIMITS")
    print("="*80 + "\n")
    
    # Create conversation with many messages
    conv_id = None
    for i in range(15):
        response = requests.post(f"{API_URL}/generate", json={
            "query": f"This is message {i+1}. Remember this number.",
            "mode": "chat",
            "conversation_id": conv_id,
            "max_history": 5  # Only keep last 5 messages
        })
        conv_id = response.json()["conversation_id"]
    
    # Ask about early messages (should not remember due to limit)
    response = requests.post(f"{API_URL}/generate", json={
        "query": "What was message number 1?",
        "mode": "chat",
        "conversation_id": conv_id,
        "max_history": 5
    })
    
    print(f"Answer: {response.json()['answer']}")
    print("(Should not remember early messages due to max_history=5)")

def manage_conversations():
    """Test conversation management endpoints"""
    print("\n" + "="*80)
    print("CONVERSATION MANAGEMENT")
    print("="*80 + "\n")
    
    # List all conversations
    response = requests.get(f"{API_URL}/conversations")
    print(f"Active conversations: {len(response.json()['conversations'])}")
    print(json.dumps(response.json(), indent=2))
    
    # Clear all conversations
    clear = requests.post(f"{API_URL}/conversation/clear")
    print(f"\n{clear.json()['message']}")
    
    # Verify cleared
    response = requests.get(f"{API_URL}/conversations")
    print(f"Active conversations after clear: {len(response.json()['conversations'])}")

if __name__ == "__main__":
    try:
        # Run tests
        test_memory_example()
        test_cross_conversation_comparison()
        test_memory_limits()
        manage_conversations()
        
    except requests.exceptions.ConnectionError:
        print("❌ Could not connect to API. Make sure the server is running:")
        print("   python main.py")
    except Exception as e:
        print(f"❌ Error: {e}")