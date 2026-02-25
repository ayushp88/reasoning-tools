

def execute_code(code):
    from ds_pycontain.python_dockerized_repl import PythonContainerREPL

    repl = PythonContainerREPL(port=7121)
    """
    Executes the given Python code in a Dockerized environment and returns the output.
    """
    try:
        output = repl.execute(code)
        return output
    except Exception as e:
        return f"Error executing code: {str(e)}"