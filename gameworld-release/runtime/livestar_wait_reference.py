"""Fixed native wait candidate and its pre-execution NLL initialization."""

WAIT_OUTPUT = "<tool_call>\n<function=wait>\n</function>\n</tool_call>"
QWEN3VL_WAIT_OUTPUT = (
    '<tool_call>\n{"name": "wait", "arguments": {}}\n</tool_call>'
)


from runtime import model_capabilities


def native_wait_output(model_key: str) -> str:
    """Returns the model's original native wait syntax."""
    return model_capabilities.get_model(model_key).wait_output


# A finite stand-in for minus infinity, not a measured model likelihood.
# The existing Top1 subtraction and threshold handle initialization unchanged.
INITIAL_WAIT_NLL = -1e6
