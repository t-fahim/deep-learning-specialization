import numpy as np


def test(test_cases, target):
    """
    Executes a list of test case dictionaries against a target function.

    Args:
        test_cases (list of dict): Each dictionary defines one validation step with:
            - "name" (str): Type of check ('datatype_check', 'shape_check', or 'equation_output_check').
            - "input" (list): Positional arguments unpacked into `target(*input)`.
            - "expected": Expected type, array (for shape), or numerical value/array.
            - "error" (str): Custom error message displayed if the check fails.
        target (callable): The user-implemented function being tested.
    """
    # Track total number of checks and how many succeed
    success = 0
    total = len(test_cases)

    for test_case in test_cases:
        # Run the target function by unpacking the input list as positional arguments
        output = target(*test_case["input"])

        # ---------------------------------------------------------
        # 1. Datatype Check: Verifies exact Python or NumPy return type
        # ---------------------------------------------------------
        if test_case["name"] == "datatype_check":
            if isinstance(output, test_case["expected"]):
                success += 1
            else:
                print(
                    f"Error: {test_case['error']} "
                    f"Expected type {test_case['expected']}, but got {type(output)}."
                )

        # ---------------------------------------------------------
        # 2. Shape Check: Verifies NumPy array dimensions match
        # ---------------------------------------------------------
        elif test_case["name"] == "shape_check":
            if output.shape == test_case["expected"].shape:
                success += 1
            else:
                print(
                    f"Error: {test_case['error']} "
                    f"Expected shape {test_case['expected'].shape}, but got {output.shape}."
                )

        # ---------------------------------------------------------
        # 3. Output Value Check: Compares numbers within float tolerance
        # ---------------------------------------------------------
        elif test_case["name"] == "equation_output_check":
            if np.allclose(output, test_case["expected"]):
                success += 1
            else:
                print(
                    f"Error: {test_case['error']} "
                    f"Expected:\n{test_case['expected']}\nGot:\n{output}"
                )

    # Print final summary only if every check in the test suite passed
    if success == total:
        print("\033[92m All tests passed!")
    else:
        print(f"\033[91m {total - success} test(s) failed out of {total}.")