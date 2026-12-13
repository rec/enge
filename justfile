set windows-shell := ["cmd.exe", "/c"]

# Run the local tests. Use 0 to run Python tests in the main process.
test workers="auto": (test-python workers) test-rust

# Import the installed wheel even if a local extension exists in the checkout.
test-python workers="auto":
    uv run --locked --no-editable python -P -m pytest -n {{workers}} test

test-rust:
    cargo test --locked -p enge-native
