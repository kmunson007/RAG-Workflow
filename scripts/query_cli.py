# scripts/query_cli.py
import sys
from app.chain import chain

def main():
    q = " ".join(sys.argv[1:]).strip() or "What is in these docs?"
    ans = chain.invoke({"question": q})
    print("\n=== ANSWER ===\n")
    print(ans)

if __name__ == "__main__":
    main()

