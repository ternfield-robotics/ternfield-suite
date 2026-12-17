"""A tool result of the suite as Model Context Protocol content: its JSON as text, its images as images."""

import base64
import json

import mcp_types as types

from ternfield import history


def content(tool: str, result: dict) -> list[types.TextContent | types.ImageContent]:
    """What the suite's chat loop sends for a result: the JSON without the images, then the images with the
    caption the suite puts before them."""
    images = result.get("images", {})
    blocks = [types.TextContent(type="text", text=json.dumps({k: v for k, v in result.items() if k != "images"}))]
    if images:
        blocks.append(types.TextContent(type="text", text=history.image_caption(list(images), tool)))
    for png in images.values():
        blocks.append(types.ImageContent(type="image", data=base64.b64encode(png).decode(), mime_type="image/png"))
    return blocks
