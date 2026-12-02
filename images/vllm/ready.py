"""Check the local server and confirm that it advertises the staged model."""

import http.client
import json
import sys


def ready(host, port, model):
    connection = http.client.HTTPConnection(host, port, timeout=2)
    try:
        connection.request("GET", "/health")
        response = connection.getresponse()
        if response.status != 200 or len(response.read(1025)) > 1024:
            return False
        connection.request("GET", "/v1/models")
        response = connection.getresponse()
        body = response.read(65537)
        if response.status != 200 or len(body) > 65536:
            return False
        models = json.loads(body)
        return any(item.get("id") == model for item in models["data"])
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, AttributeError):
        return False
    finally:
        connection.close()


if __name__ == "__main__":
    sys.exit(0 if ready(sys.argv[1], int(sys.argv[2]), sys.argv[3]) else 1)
