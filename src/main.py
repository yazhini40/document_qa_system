import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from retrieval import answer_question

def main():
    print("=" * 50)
    print("Welcome to Document Q&A System!")
    print("=" * 50)
    print("Type your question and press Enter.")
    print("Type 'quit' to exit.")
    print("=" * 50)
    
    while True:
        print()
        query = input("Your question: ").strip()
        
        if query.lower() == "quit":
            print("Goodbye!")
            break
        
        if query == "":
            print("Please enter a question!")
            continue
        
        answer = answer_question(query)
        print("\n" + "=" * 50)
        print("ANSWER:")
        print("=" * 50)
        print(answer)
        print("=" * 50)

if __name__ == "__main__":
    main()