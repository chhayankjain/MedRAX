"""Regression tests: tool-call errors reach the model instead of ending the run.

Uses AgentProbe's scripted model (test-only dependency, no model weights, keys or
network): pip install "agentprobe-toolkit[langchain]>=1.6"

Both tests fail on main (the run raises ValidationError, and the saved thread keeps
a tool call with no result) and pass with the fix in fix/tool-call-errors.
"""

import importlib.util
import tempfile
from pathlib import Path

from agentprobe.testing import probe, script
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from medrax.agent.agent import Agent

# Load the image visualizer tool by file path: importing medrax.tools would also
# load the model-backed tools (torch, model weights), which this test doesn't need.
_UTILS = Path(__file__).resolve().parents[1] / "medrax" / "tools" / "utils.py"
_spec = importlib.util.spec_from_file_location("medrax_tools_utils", _UTILS)
_utils = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_utils)
ImageVisualizerTool = _utils.ImageVisualizerTool


def test_bad_arguments_reach_the_model():
    with probe() as p:
        model = p.model(
            script.tool_call(
                "image_visualizer", {"path": "/data/xray.png"}
            ),  # wrong arg name
            script.reply("I could not display the image."),
            max_calls=5,
        )
        agent = Agent(
            model.langchain(), [ImageVisualizerTool()], log_dir=tempfile.mkdtemp()
        )
        r = p.run(agent.workflow, {"messages": [HumanMessage("Show the X-ray")]})
        r.assert_no_crash()
        r.assert_model_received(
            "image_path", role="tool"
        )  # the validation error came back
        r.assert_every_tool_call_answered()


def test_thread_has_no_unanswered_tool_call_after_bad_arguments():
    with probe() as p:
        model = p.model(
            script.tool_call("image_visualizer", {"path": "/data/xray.png"}),
            script.reply("I could not display the image."),
            script.reply("Hello again."),
            max_calls=5,
        )
        agent = Agent(
            model.langchain(),
            [ImageVisualizerTool()],
            checkpointer=MemorySaver(),
            log_dir=tempfile.mkdtemp(),
        )
        cfg = {"configurable": {"thread_id": "t"}}
        send = lambda text: agent.workflow.invoke(
            {"messages": [HumanMessage(text)]}, cfg
        )
        p.run(send, "Show the X-ray")
        r = p.run(send, "Are you there?")
        r.assert_no_crash()
        r.assert_every_tool_call_answered()
