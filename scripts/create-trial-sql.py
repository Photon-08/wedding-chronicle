
import argparse
import json
import subprocess
import time

import requests
import google.auth

from google.auth.transport.requests import Request


MCP_ENDPOINT = "https://sqladmin.googleapis.com/mcp"

POLL_INTERVAL = 30
MAX_WAIT_SECONDS = 1800


def get_credentials(project_id):

    credentials, _ = google.auth.default(
        scopes=[
            "https://www.googleapis.com/auth/cloud-platform"
        ],
        quota_project_id=project_id
    )

    credentials.refresh(Request())

    return credentials


def parse_mcp_response(response):

    response.raise_for_status()

    # Support normal JSON responses
    if "application/json" in response.headers.get(
        "Content-Type", ""
    ):

        return response.json()

    # Support MCP server-sent event responses
    for line in response.text.splitlines():

        if line.startswith("data:"):

            payload = line[5:].strip()

            if not payload:
                continue

            result = json.loads(payload)

            if (
                "result" in result
                or "error" in result
            ):

                return result

    raise RuntimeError(
        "No valid MCP response was received."
    )


def call_mcp(credentials, project_id, tool, arguments):

    if not credentials.valid:

        credentials.refresh(Request())

    headers = {
        "Authorization": f"Bearer {credentials.token}",
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "x-goog-user-project": project_id,
        "Mcp-Method": "tools/call",
        "MCP-Protocol-Version": "2026-07-28"
    }

    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": tool,
            "arguments": arguments
        }
    }

    response = requests.post(
        MCP_ENDPOINT,
        headers=headers,
        json=payload,
        timeout=180
    )

    data = parse_mcp_response(response)

    if "error" in data:

        raise RuntimeError(
            json.dumps(data["error"], indent=2)
        )

    result = data.get("result", {})

    if result.get("isError"):

        raise RuntimeError(
            json.dumps(result, indent=2)
        )

    structured = result.get("structuredContent")

    if structured is not None:

        return structured

    for item in result.get("content", []):

        if item.get("type") == "text":

            try:

                return json.loads(item["text"])

            except json.JSONDecodeError:

                continue

    raise RuntimeError(
        f"Unexpected MCP response: {result}"
    )


def list_instances(project_id):

    output = subprocess.check_output(
        [
            "gcloud",
            "sql",
            "instances",
            "list",
            f"--project={project_id}",
            "--format=json"
        ],
        text=True
    )

    return json.loads(output)


def describe_instance(project_id, instance_name):

    output = subprocess.check_output(
        [
            "gcloud",
            "sql",
            "instances",
            "describe",
            instance_name,
            f"--project={project_id}",
            "--format=json"
        ],
        text=True
    )

    return json.loads(output)


def wait_for_instance(project_id, instance_name):

    start_time = time.monotonic()

    while (
        time.monotonic() - start_time
        < MAX_WAIT_SECONDS
    ):

        instances = list_instances(project_id)

        instance = next(
            (
                item for item in instances
                if item["name"] == instance_name
            ),
            None
        )

        if instance:

            state = instance.get("state")

            print(f"Instance state: {state}")

            if state == "RUNNABLE":

                return describe_instance(
                    project_id,
                    instance_name
                )

            if state == "FAILED":

                raise RuntimeError(
                    "Cloud SQL provisioning failed."
                )

        else:

            print("Waiting for instance registration...")

        time.sleep(POLL_INTERVAL)

    raise TimeoutError(
        "Cloud SQL creation did not complete "
        "within 30 minutes."
    )


def create_trial_instance(
    project_id,
    instance_name,
    region
):

    instances = list_instances(project_id)

    # Safety guard:
    # Do not assume an existing instance is free.

    if instances:

        raise RuntimeError(
            "This project already contains Cloud SQL "
            "instances. Refusing to provision or reuse "
            "an instance automatically. Verify its "
            "trial status before proceeding."
        )

    credentials = get_credentials(project_id)

    print("Requesting a 30-day FREE TRIAL instance.")
    print(f"Project: {project_id}")
    print(f"Instance: {instance_name}")
    print(f"Region: {region}")

    # Official Cloud SQL MCP schema.
    # Do not remove freeTrial=True.

    arguments = {
        "project": project_id,
        "name": instance_name,
        "databaseVersion": "POSTGRES_16",
        "region": region,
        "freeTrial": True,
        "ipv4Enabled": True
    }

    result = call_mcp(
        credentials=credentials,
        project_id=project_id,
        tool="create_instance",
        arguments=arguments
    )

    print(
        "Trial creation request accepted:"
    )

    print(json.dumps(result, indent=2))

    operation_name = result.get("name")

    if operation_name:

        subprocess.run(
            [
                "gcloud",
                "sql",
                "operations",
                "wait",
                operation_name,
                f"--project={project_id}",
                "--timeout=1800"
            ],
            check=True
        )

    instance = wait_for_instance(
        project_id,
        instance_name
    )

    if instance.get("region") != region:

        raise RuntimeError(
            "Instance region does not match "
            "the requested region."
        )

    if not instance.get(
        "databaseVersion", ""
    ).startswith("POSTGRES"):

        raise RuntimeError(
            "Unexpected database engine."
        )

    print("\nInstance provisioning completed.")

    print(
        "Connection name:",
        instance.get("connectionName")
    )

    print(
        "Database version:",
        instance.get("databaseVersion")
    )

    print(
        "Edition:",
        instance.get("settings", {}).get("edition")
    )

    print(
        "Tier:",
        instance.get("settings", {}).get("tier")
    )

    return instance


def main():

    parser = argparse.ArgumentParser(
        description="Create a free Cloud SQL trial instance"
    )

    parser.add_argument(
        "--project",
        required=True
    )

    parser.add_argument(
        "--instance",
        default="wedding-postgres"
    )

    parser.add_argument(
        "--region",
        default="us-central1"
    )

    args = parser.parse_args()

    try:

        create_trial_instance(
            project_id=args.project,
            instance_name=args.instance,
            region=args.region
        )

    except Exception as error:

        print("\nTrial provisioning failed:")
        print(error)

        print(
            "\nNo regular paid Cloud SQL instance "
            "will be created as a fallback."
        )

        raise SystemExit(1)


if __name__ == "__main__":

    main()
