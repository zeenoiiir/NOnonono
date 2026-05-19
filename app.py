from flask import Flask, render_template, request

from methods.lu_doolittle import solve_lu


app = Flask(__name__)

MIN_MATRIX_SIZE = 2
MAX_MATRIX_SIZE = 8

DEFAULT_SIZE = 3

DEFAULT_A = [
    [2.0, -1.0, -2.0],
    [-4.0, 6.0, 3.0],
    [-4.0, -2.0, 8.0],
]

DEFAULT_B = [-2.0, 9.0, -5.0]


def blank_matrix(size: int):
    return [[0.0 for _ in range(size)] for _ in range(size)]


def blank_vector(size: int):
    return [0.0 for _ in range(size)]


def parse_float(value: str, field_name: str) -> float:
    cleaned = value.strip()

    if cleaned == "":
        raise ValueError(f"{field_name} is required.")

    try:
        return float(cleaned)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be a valid number.") from exc


def parse_matrix_size(value: str) -> int:
    try:
        size = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Matrix size must be a whole number.") from exc

    if size < MIN_MATRIX_SIZE or size > MAX_MATRIX_SIZE:
        raise ValueError(f"Matrix size must be between {MIN_MATRIX_SIZE} and {MAX_MATRIX_SIZE}.")

    return size


def read_matrix_and_vector_from_form(form):
    size = parse_matrix_size(form.get("matrix_size", str(DEFAULT_SIZE)))
    a = []
    b = []

    for i in range(size):
        row = []
        for j in range(size):
            field = f"a{i + 1}_{j + 1}"
            row.append(parse_float(form.get(field, ""), f"A[{i + 1},{j + 1}]"))
        a.append(row)

    for i in range(size):
        field = f"b{i + 1}"
        b.append(parse_float(form.get(field, ""), f"b[{i + 1}]"))

    return size, a, b


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    matrix_size = DEFAULT_SIZE
    a_values = DEFAULT_A
    b_values = DEFAULT_B

    if request.method == "POST":
        try:
            matrix_size, a_values, b_values = read_matrix_and_vector_from_form(request.form)
            result = solve_lu(a_values, b_values)
        except ValueError as exc:
            error = str(exc)
            try:
                matrix_size = parse_matrix_size(request.form.get("matrix_size", str(DEFAULT_SIZE)))
            except ValueError:
                matrix_size = DEFAULT_SIZE

            a_values = blank_matrix(matrix_size)
            b_values = blank_vector(matrix_size)

            for i in range(matrix_size):
                for j in range(matrix_size):
                    raw_value = request.form.get(f"a{i + 1}_{j + 1}", "")
                    try:
                        a_values[i][j] = float(raw_value)
                    except (TypeError, ValueError):
                        a_values[i][j] = raw_value

            for i in range(matrix_size):
                raw_value = request.form.get(f"b{i + 1}", "")
                try:
                    b_values[i] = float(raw_value)
                except (TypeError, ValueError):
                    b_values[i] = raw_value

    return render_template(
        "index.html",
        result=result,
        error=error,
        matrix_size=matrix_size,
        min_matrix_size=MIN_MATRIX_SIZE,
        max_matrix_size=MAX_MATRIX_SIZE,
        a_values=a_values,
        b_values=b_values,
    )


if __name__ == "__main__":
    app.run(debug=True)
