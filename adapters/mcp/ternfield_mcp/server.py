"""The Model Context Protocol server of one attempt: the suite's manual-mode tools, each call passed to the attempt.

Calls are carried out on the event loop's thread, one after the other: the simulator and its renderer belong to the
thread that made them, and a call that arrives while another runs has waited no think time."""

import mcp_types as types
from mcp.server.lowlevel import Server

from ternfield import VERSION
from ternfield.agent_spec import tool_specs

from .attempt import MODE, Attempt
from .content import content
from .instruction import instruction, job_message, system_text

NAME = "ternfield"
SYSTEM_TEXT_URI = "ternfield://system-text"
JOB_MESSAGE_URI = "ternfield://job-message"


def tools(task: str) -> list[types.Tool]:
    """The suite's manual-mode tools of the job, finish included, with the suite's descriptions and schemas."""
    return [
        types.Tool(name=spec["name"], description=spec["description"], input_schema=spec["parameters"])
        for spec in tool_specs(task, MODE)
    ]


RESOURCES = [
    types.Resource(uri=uri, name=name, description=description, mime_type="text/plain")
    for uri, name, description in (
        (SYSTEM_TEXT_URI, "system-text", "The system text of the suite's manual mode for this job."),
        (JOB_MESSAGE_URI, "job-message", "The first message of the job: its instruction and its limits."),
    )
]  # the two parts of the server's `instructions`, for a harness that sends them apart
TEXT_OF = {SYSTEM_TEXT_URI: system_text, JOB_MESSAGE_URI: job_message}


def make_server(attempt: Attempt) -> Server:
    offered = tools(attempt.session.task)

    async def list_tools(ctx, params) -> types.ListToolsResult:
        attempt.tools_listed()
        return types.ListToolsResult(tools=offered)

    async def call_tool(ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
        arguments = {} if params.arguments is None else params.arguments
        return types.CallToolResult(content=content(params.name, attempt.call(params.name, arguments)))

    async def list_resources(ctx, params) -> types.ListResourcesResult:
        return types.ListResourcesResult(resources=RESOURCES)

    async def read_resource(ctx, params: types.ReadResourceRequestParams) -> types.ReadResourceResult:
        if params.uri not in TEXT_OF:
            raise ValueError(f"unknown resource {params.uri!r}")
        text = TEXT_OF[params.uri](attempt.session)
        return types.ReadResourceResult(
            contents=[types.TextResourceContents(uri=params.uri, mime_type="text/plain", text=text)]
        )

    return Server(
        NAME,
        version=VERSION,
        instructions=instruction(attempt.session),
        on_list_tools=list_tools,
        on_call_tool=call_tool,
        on_list_resources=list_resources,
        on_read_resource=read_resource,
    )
