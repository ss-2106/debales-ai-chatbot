"""
CLI interface for the Debales AI Chatbot.
Simple REPL loop for terminal-based interaction.
"""

import sys
from config import validate_config
from knowledge_base import get_vectorstore
from graph import run_agent


def print_banner():
    """Print the CLI welcome banner."""
    banner = """
╔═══════════════════════════════════════════════════╗
║          🤖 Debales AI Assistant Chatbot          ║
║                                                   ║
║  Ask me anything about Debales AI or any topic!   ║
║  Type 'quit' or 'exit' to stop.                   ║
╚═══════════════════════════════════════════════════╝
"""
    print(banner)


def main():
    """Main CLI loop."""
    # Validate configuration
    try:
        validate_config()
    except ValueError as e:
        print(f"\n❌ {e}")
        print("\nPlease create a .env file with your API keys.")
        print("See .env.example for reference.")
        sys.exit(1)

    # Initialize knowledge base
    print("🔄 Initializing knowledge base...")
    try:
        get_vectorstore()
        print("✅ Knowledge base ready!\n")
    except Exception as e:
        print(f"❌ Error initializing knowledge base: {e}")
        sys.exit(1)

    print_banner()

    while True:
        try:
            # Get user input
            query = input("\n🧑 You: ").strip()

            if not query:
                continue

            if query.lower() in ("quit", "exit", "q"):
                print("\n👋 Goodbye! Thanks for using Debales AI Assistant.")
                break

            # Run the agent
            result = run_agent(query)

            # Display response
            print(f"\n🤖 Debales AI Assistant:")
            print(f"{'─' * 40}")
            print(result["response"])
            print(f"{'─' * 40}")
            print(f"📌 Route: {result['route']} | Sources: {', '.join(result['sources_used'])}")

        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("Please try again with a different question.")


if __name__ == "__main__":
    main()
