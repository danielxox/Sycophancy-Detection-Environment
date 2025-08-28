import sys
import subprocess
from dotenv import load_dotenv

def main():
    """Loads .env and runs vf-eval with passthrough arguments."""
    # Load the .env file from the current directory
    load_dotenv()
    
    print("✅ .env file loaded. Running evaluation...")

    # Base command
    command = ["uv", "run", "--", "vf-eval", "vf_sycophancy_env"]
    
    # Add any additional arguments passed to this script
    command.extend(sys.argv[1:])

    # Execute the command
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Evaluation script failed with exit code {e.returncode}", file=sys.stderr)
    except FileNotFoundError:
        print("\n❌ Error: 'uv' command not found.", file=sys.stderr)
        print("Please ensure uv is installed and in your PATH.", file=sys.stderr)

if __name__ == "__main__":
    main()
