"""Start the local Streamlit server and verify its health endpoint."""
import http.client
import socket

# Starts a fixed local command during the smoke test.
import subprocess  # nosec B404
import sys
import time

with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
# The command and executable are fixed; port comes from the local OS.
process = subprocess.Popen(  # nosec B603
    [sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless=true",
     "--server.address=127.0.0.1", f"--server.port={port}"],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
)
try:
    for _ in range(60):
        if process.poll() is not None:
            raise RuntimeError("Streamlit exited before becoming healthy")
        try:
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
            try:
                connection.request("GET", "/_stcore/health")
                if connection.getresponse().read() == b"ok":
                    print("Streamlit server healthy")
                    break
            finally:
                connection.close()
        except OSError:
            time.sleep(0.5)
    else:
        raise RuntimeError("Streamlit did not become healthy")
finally:
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
