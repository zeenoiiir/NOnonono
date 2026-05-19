from typing import Dict, List, Tuple

NumberMatrix = List[List[float]]
NumberVector = List[float]


def round_matrix(matrix: NumberMatrix, decimals: int = 6) -> NumberMatrix:
    return [[round(value, decimals) for value in row] for row in matrix]


def round_vector(vector: NumberVector, decimals: int = 6) -> NumberVector:
    return [round(value, decimals) for value in vector]


def format_number(value: float) -> str:
    if abs(value) < 1.0e-12:
        value = 0.0

    if float(value).is_integer():
        return str(int(value))

    return f"{value:.6g}"


def format_sum_terms(terms: List[Tuple[float, float, str]]) -> str:
    if not terms:
        return "0"

    rendered_terms = []
    for left, right, label in terms:
        rendered_terms.append(f"({format_number(left)})({format_number(right)})")

    return " + ".join(rendered_terms)


def validate_square_matrix(a: NumberMatrix) -> None:
    if not a:
        raise ValueError("Matrix A must not be empty.")

    n = len(a)

    for row in a:
        if len(row) != n:
            raise ValueError("Matrix A must be square.")


def doolittle_decomposition(a: NumberMatrix, tolerance: float = 1.0e-12) -> Tuple[NumberMatrix, NumberMatrix, List[str]]:
    validate_square_matrix(a)

    n = len(a)
    lower = [[0.0 for _ in range(n)] for _ in range(n)]
    upper = [[0.0 for _ in range(n)] for _ in range(n)]
    steps: List[str] = []

    for i in range(n):
        lower[i][i] = 1.0

    steps.append(
        "Start with Doolittle's rule: L has 1 on the main diagonal, values below the diagonal, and 0 above the diagonal. U has values on and above the diagonal, and 0 below the diagonal."
    )

    for i in range(n):
        steps.append(f"Pivot row/column {i + 1}: compute row {i + 1} of U, then column {i + 1} of L.")

        for k in range(i, n):
            terms = []
            summation = 0.0

            for j in range(i):
                product = lower[i][j] * upper[j][k]
                summation += product
                terms.append((lower[i][j], upper[j][k], f"L[{i + 1},{j + 1}]U[{j + 1},{k + 1}]"))

            upper[i][k] = a[i][k] - summation

            if not terms:
                steps.append(
                    f"U[{i + 1},{k + 1}] = A[{i + 1},{k + 1}] = {format_number(a[i][k])}. "
                    f"There are no previous terms yet, so U[{i + 1},{k + 1}] = {format_number(upper[i][k])}."
                )
            else:
                term_text = format_sum_terms(terms)
                steps.append(
                    f"U[{i + 1},{k + 1}] = A[{i + 1},{k + 1}] - Σ(L[{i + 1},j]U[j,{k + 1}]) "
                    f"= {format_number(a[i][k])} - [{term_text}] "
                    f"= {format_number(a[i][k])} - {format_number(summation)} "
                    f"= {format_number(upper[i][k])}."
                )

        if abs(upper[i][i]) < tolerance:
            raise ValueError(
                "Zero or near-zero pivot encountered. Basic Doolittle LU decomposition cannot continue without pivoting."
            )

        for k in range(i + 1, n):
            terms = []
            summation = 0.0

            for j in range(i):
                product = lower[k][j] * upper[j][i]
                summation += product
                terms.append((lower[k][j], upper[j][i], f"L[{k + 1},{j + 1}]U[{j + 1},{i + 1}]"))

            numerator = a[k][i] - summation
            lower[k][i] = numerator / upper[i][i]

            if not terms:
                steps.append(
                    f"L[{k + 1},{i + 1}] = A[{k + 1},{i + 1}] / U[{i + 1},{i + 1}] "
                    f"= {format_number(a[k][i])} / {format_number(upper[i][i])} "
                    f"= {format_number(lower[k][i])}."
                )
            else:
                term_text = format_sum_terms(terms)
                steps.append(
                    f"L[{k + 1},{i + 1}] = [A[{k + 1},{i + 1}] - Σ(L[{k + 1},j]U[j,{i + 1}])] / U[{i + 1},{i + 1}] "
                    f"= [{format_number(a[k][i])} - ({term_text})] / {format_number(upper[i][i])} "
                    f"= [{format_number(a[k][i])} - {format_number(summation)}] / {format_number(upper[i][i])} "
                    f"= {format_number(numerator)} / {format_number(upper[i][i])} "
                    f"= {format_number(lower[k][i])}."
                )

        if i + 1 < n:
            for k in range(i + 1, n):
                upper[k][i] = 0.0
                steps.append(
                    f"U[{k + 1},{i + 1}] = 0 because U is an upper triangular matrix, so every entry below the main diagonal is automatically 0."
                )

    steps.append("The decomposition is complete. Matrix A is now represented as A = LU.")
    return lower, upper, steps


def forward_substitution(lower: NumberMatrix, b: NumberVector) -> Tuple[NumberVector, List[str]]:
    n = len(lower)
    y = [0.0 for _ in range(n)]
    steps: List[str] = []

    steps.append("Solve Ly = b from top to bottom because L is lower triangular.")

    for i in range(n):
        terms = []
        summation = 0.0

        for j in range(i):
            product = lower[i][j] * y[j]
            summation += product
            terms.append((lower[i][j], y[j], f"L[{i + 1},{j + 1}]y{j + 1}"))

        y[i] = b[i] - summation

        if not terms:
            steps.append(
                f"Row {i + 1}: y{i + 1} = b{i + 1} = {format_number(b[i])}. "
                f"Since L[{i + 1},{i + 1}] = 1 and there are no previous y-values, y{i + 1} = {format_number(y[i])}."
            )
        else:
            term_text = format_sum_terms(terms)
            steps.append(
                f"Row {i + 1}: y{i + 1} = b{i + 1} - Σ(L[{i + 1},j]y[j]) "
                f"= {format_number(b[i])} - [{term_text}] "
                f"= {format_number(b[i])} - {format_number(summation)} "
                f"= {format_number(y[i])}."
            )

    return y, steps


def back_substitution(upper: NumberMatrix, y: NumberVector, tolerance: float = 1.0e-12) -> Tuple[NumberVector, List[str]]:
    n = len(upper)
    x = [0.0 for _ in range(n)]
    steps: List[str] = []

    steps.append("Solve Ux = y from bottom to top because U is upper triangular.")

    for i in range(n - 1, -1, -1):
        if abs(upper[i][i]) < tolerance:
            raise ValueError("Zero pivot encountered during back substitution.")

        terms = []
        summation = 0.0

        for j in range(i + 1, n):
            product = upper[i][j] * x[j]
            summation += product
            terms.append((upper[i][j], x[j], f"U[{i + 1},{j + 1}]x{j + 1}"))

        numerator = y[i] - summation
        x[i] = numerator / upper[i][i]

        if not terms:
            steps.append(
                f"Row {i + 1}: x{i + 1} = y{i + 1} / U[{i + 1},{i + 1}] "
                f"= {format_number(y[i])} / {format_number(upper[i][i])} "
                f"= {format_number(x[i])}."
            )
        else:
            term_text = format_sum_terms(terms)
            steps.append(
                f"Row {i + 1}: x{i + 1} = [y{i + 1} - Σ(U[{i + 1},j]x[j])] / U[{i + 1},{i + 1}] "
                f"= [{format_number(y[i])} - ({term_text})] / {format_number(upper[i][i])} "
                f"= [{format_number(y[i])} - {format_number(summation)}] / {format_number(upper[i][i])} "
                f"= {format_number(numerator)} / {format_number(upper[i][i])} "
                f"= {format_number(x[i])}."
            )

    steps.reverse()
    steps.insert(0, "The final solution vector x is obtained after all back substitution rows are solved.")
    return x, steps


def multiply_matrix_vector(a: NumberMatrix, x: NumberVector) -> NumberVector:
    return [sum(row[j] * x[j] for j in range(len(x))) for row in a]


def determinant_from_upper(upper: NumberMatrix) -> float:
    determinant = 1.0
    for i in range(len(upper)):
        determinant *= upper[i][i]
    return determinant




def latex_number(value: float) -> str:
    if abs(value) < 1.0e-12:
        value = 0.0

    if float(value).is_integer():
        return str(int(value))

    return f"{value:.6g}"


def latex_term(coefficient: float, variable: str, is_first: bool) -> str:
    if abs(coefficient) < 1.0e-12:
        return ""

    sign = "-" if coefficient < 0 else "+"
    absolute = abs(coefficient)

    if abs(absolute - 1.0) < 1.0e-12:
        core = variable
    else:
        core = f"{latex_number(absolute)}{variable}"

    if is_first:
        return f"-{core}" if sign == "-" else core

    return f" {sign} {core}"


def build_forward_equations(lower: NumberMatrix, b: NumberVector, y: NumberVector) -> List[str]:
    equations: List[str] = []

    for i in range(len(lower)):
        left_terms = []

        for j in range(i + 1):
            variable = f"y_{{{j + 1}}}"
            term = latex_term(lower[i][j], variable, len(left_terms) == 0)

            if term:
                left_terms.append(term)

        left_side = "".join(left_terms) if left_terms else "0"
        equations.append(
            f"{left_side} = {latex_number(b[i])} \\Rightarrow y_{{{i + 1}}} = {latex_number(y[i])}"
        )

    return equations


def build_backward_equations(upper: NumberMatrix, y: NumberVector, x: NumberVector) -> List[str]:
    equations: List[str] = []
    n = len(upper)

    for i in range(n - 1, -1, -1):
        left_terms = []

        for j in range(i, n):
            variable = f"x_{{{j + 1}}}"
            term = latex_term(upper[i][j], variable, len(left_terms) == 0)

            if term:
                left_terms.append(term)

        left_side = "".join(left_terms) if left_terms else "0"
        equations.append(
            f"{left_side} = {latex_number(y[i])} \\Rightarrow x_{{{i + 1}}} = {latex_number(x[i])}"
        )

    return equations


def solve_lu(a: NumberMatrix, b: NumberVector) -> Dict[str, object]:
    validate_square_matrix(a)

    if len(a) != len(b):
        raise ValueError("The number of rows in A must match the number of values in b.")

    lower, upper, decomposition_steps = doolittle_decomposition(a)
    y, forward_steps = forward_substitution(lower, b)
    x, backward_steps = back_substitution(upper, y)
    verification = multiply_matrix_vector(a, x)
    determinant = determinant_from_upper(upper)
    forward_equations = build_forward_equations(lower, b, y)
    backward_equations = build_backward_equations(upper, y, x)

    return {
        "A": round_matrix(a),
        "b": round_vector(b),
        "L": round_matrix(lower),
        "U": round_matrix(upper),
        "y": round_vector(y),
        "x": round_vector(x),
        "Ax": round_vector(verification),
        "determinant": round(determinant, 6),
        "forward_equations": forward_equations,
        "backward_equations": backward_equations,
        "decomposition_steps": decomposition_steps,
        "forward_steps": forward_steps,
        "backward_steps": backward_steps,
    }
