import numpy as np
from test_utils import test


def basic_sigmoid_test(target):
    """Tests scalar sigmoid implementation using Python's math module."""
    x = 1
    expected_output = 0.7310585786300049  # 1 / (1 + e^-1)

    test_cases = [
        {
            "name": "datatype_check",
            "input": [x],
            "expected": float,  # Must return a native Python float, not a NumPy array
            "error": "Datatype mismatch.",
        },
        {
            "name": "equation_output_check",
            "input": [x],
            "expected": expected_output,
            "error": "Wrong output.",
        },
    ]

    test(test_cases, target)


def sigmoid_test(target):
    """Tests vectorized sigmoid implementation on a 1D NumPy array."""
    x = np.array([1, 2, 3])
    expected_output = np.array([0.73105858, 0.88079708, 0.95257413])

    test_cases = [
        {
            "name": "datatype_check",
            "input": [x],
            "expected": np.ndarray,
            "error": "Datatype mismatch.",
        },
        {
            "name": "shape_check",
            "input": [x],
            "expected": expected_output,  # Expects shape (3,)
            "error": "Wrong shape.",
        },
        {
            "name": "equation_output_check",
            "input": [x],
            "expected": expected_output,
            "error": "Wrong output.",
        },
    ]

    test(test_cases, target)


def sigmoid_derivative_test(target):
    """Tests gradient of sigmoid: s * (1 - s) on a 1D NumPy array."""
    x = np.array([1, 2, 3])
    expected_output = np.array([0.19661193, 0.10499359, 0.04517666])

    test_cases = [
        {
            "name": "datatype_check",
            "input": [x],
            "expected": np.ndarray,
            "error": "The function should return a numpy array.",
        },
        {
            "name": "shape_check",
            "input": [x],
            "expected": expected_output,  # Expects shape (3,)
            "error": "Wrong shape.",
        },
        {
            "name": "equation_output_check",
            "input": [x],
            "expected": expected_output,
            "error": "Wrong output.",
        },
    ]

    test(test_cases, target)


def image2vector_test(target):
    """Tests reshaping a 3D image tensor (3, 3, 2) into a 2D column vector (18, 1)."""
    # 3D array with shape (length=3, height=3, depth=2) -> 18 total elements
    image = np.array(
        [
            [[0.67826139, 0.29380381], [0.90714982, 0.52835647], [0.4215251, 0.45017551]],
            [[0.92814219, 0.96677647], [0.85304703, 0.52351845], [0.19981397, 0.27417313]],
            [[0.60659855, 0.00533165], [0.10820313, 0.49978937], [0.34144279, 0.94630077]],
        ]
    )

    # Flattened into an explicit 2D column vector of shape (18, 1)
    expected_output = np.array(
        [
            [0.67826139],
            [0.29380381],
            [0.90714982],
            [0.52835647],
            [0.4215251],
            [0.45017551],
            [0.92814219],
            [0.96677647],
            [0.85304703],
            [0.52351845],
            [0.19981397],
            [0.27417313],
            [0.60659855],
            [0.00533165],
            [0.10820313],
            [0.49978937],
            [0.34144279],
            [0.94630077],
        ]
    )

    test_cases = [
        {
            "name": "datatype_check",
            "input": [image],
            "expected": np.ndarray,
            "error": "The function should return a numpy array.",
        },
        {
            "name": "shape_check",
            "input": [image],
            "expected": expected_output,  # Fails if shaped as 1D (18,) instead of (18, 1)
            "error": "Wrong shape",
        },
        {
            "name": "equation_output_check",
            "input": [image],
            "expected": expected_output,
            "error": "Wrong output",
        },
    ]

    test(test_cases, target)


def normalizeRows_test(target):
    """Tests L2 row-wise normalization across axis=1."""
    # Row 0 norm: sqrt(0^2 + 3^2 + 4^2) = 5.0
    # Row 1 norm: sqrt(1^2 + 6^2 + 4^2) = sqrt(53) ≈ 7.28011
    x = np.array([[0, 3, 4], [1, 6, 4]])
    expected_output = np.array(
        [[0.0, 0.6, 0.8], [0.13736056, 0.82416338, 0.54944226]]
    )

    test_cases = [
        {
            "name": "datatype_check",
            "input": [x],
            "expected": np.ndarray,
            "error": "The function should return a numpy array.",
        },
        {
            "name": "shape_check",
            "input": [x],
            "expected": expected_output,  # Expects shape (2, 3)
            "error": "Wrong shape",
        },
        {
            "name": "equation_output_check",
            "input": [x],
            "expected": expected_output,
            "error": "Wrong output",
        },
    ]

    test(test_cases, target)


def softmax_test(target):
    """Tests row-wise softmax probabilities across axis=1 (each row sums to 1)."""
    x = np.array([[9, 2, 5, 0, 0], [7, 5, 0, 0, 0]])
    expected_output = np.array(
        [
            [9.80897665e-01, 8.94462891e-04, 1.79657674e-02, 1.21052389e-04, 1.21052389e-04],
            [8.78679856e-01, 1.18916387e-01, 8.01252314e-04, 8.01252314e-04, 8.01252314e-04],
        ]
    )

    test_cases = [
        {
            "name": "datatype_check",
            "input": [x],
            "expected": np.ndarray,
            "error": "The function should return a numpy array.",
        },
        {
            "name": "shape_check",
            "input": [x],
            "expected": expected_output,  # Expects shape (2, 5)
            "error": "Wrong shape",
        },
        {
            "name": "equation_output_check",
            "input": [x],
            "expected": expected_output,
            "error": "Wrong output",
        },
    ]

    test(test_cases, target)


def L1_test(target):
    """Tests L1 loss: sum(|y - yhat|)."""
    yhat = np.array([0.9, 0.2, 0.1, 0.4, 0.9])
    y = np.array([1, 0, 0, 1, 1])
    expected_output = 1.1  # |1-0.9| + |0-0.2| + |0-0.1| + |1-0.4| + |1-0.9|

    test_cases = [
        {
            "name": "datatype_check",
            "input": [yhat, y],  # Unpacked as target(yhat, y)
            "expected": float,
            "error": "The function should return a float.",
        },
        {
            "name": "equation_output_check",
            "input": [yhat, y],
            "expected": expected_output,
            "error": "Wrong output",
        },
    ]

    test(test_cases, target)


def L2_test(target):
    """Tests L2 loss: sum((y - yhat)^2)."""
    yhat = np.array([0.9, 0.2, 0.1, 0.4, 0.9])
    y = np.array([1, 0, 0, 1, 1])
    expected_output = 0.43  # 0.1^2 + (-0.2)^2 + (-0.1)^2 + 0.6^2 + 0.1^2

    test_cases = [
        {
            "name": "datatype_check",
            "input": [yhat, y],  # Unpacked as target(yhat, y)
            "expected": float,
            "error": "The function should return a float.",
        },
        {
            "name": "equation_output_check",
            "input": [yhat, y],
            "expected": expected_output,
            "error": "Wrong output",
        },
    ]

    test(test_cases, target)