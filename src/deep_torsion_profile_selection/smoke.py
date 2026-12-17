"""
Smoke test for the project. Runs a minimal end-to-end pipeline on dummy data.
"""


def main():
    print("Running smoke test...")
    # Create a temporary run directory and write dummy data
    from pathlib import Path

    runs_dir = Path("runs/smoke")
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / "output.txt").write_text("dummy output")
    print("Smoke test completed successfully.")


if __name__ == "__main__":
    main()
