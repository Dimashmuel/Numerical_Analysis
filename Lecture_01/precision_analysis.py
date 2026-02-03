"""
Lecture 01 - Exercise 1: Numerical Precision Analysis

This module demonstrates the fundamental limitations of binary floating-point
representation in computers and implements robust comparison methods for
numerical computations.

Mathematical Context:
--------------------
The expression: |3.0 * (4.0 / 3.0 - 1) - 1|
Theoretically, this should equal 0.0:
    4.0 / 3.0 = 1.333...
    4.0 / 3.0 - 1 = 0.333...
    3.0 * 0.333... = 1.0
    1.0 - 1 = 0.0

However, in binary floating-point arithmetic (IEEE 754), the result is NOT zero
due to representation errors:

Why the result is not 0.0:
--------------------------
1. The fraction 1/3 cannot be represented exactly in binary (just as it cannot
   be in decimal - 0.333...)
2. In IEEE 754 double precision, 4.0/3.0 is stored as an approximation with
   ~16 decimal digits of precision
3. Each arithmetic operation (division, subtraction, multiplication) introduces
   small rounding errors
4. These errors accumulate through the sequence of operations
5. The final result is a very small number (on the order of 1e-16) instead of
   exactly 0.0

This demonstrates the critical importance of using epsilon-based comparisons
rather than exact equality checks in numerical computing.
"""

from machine_epsilon import calculate_machine_epsilon, get_unit_roundoff


def is_effectively_zero(value, epsilon=None):
    """
    Check if a numerical value is effectively zero within a specified tolerance.
    
    This function implements an absolute error comparison, which is appropriate
    when comparing values to zero. For comparing two non-zero values, relative
    error comparison would be more suitable.
    
    Mathematical Background:
    -----------------------
    Absolute Error: |value - 0| = |value|
    We check: |value| < epsilon
    
    If |value| < epsilon, we consider value ≈ 0
    
    When to use Absolute vs Relative Error:
    ---------------------------------------
    - **Absolute Error**: Used when comparing to zero or when the magnitude of
      expected values is known and bounded. Appropriate for:
      * Checking if x ≈ 0
      * When values are close to machine epsilon
      * When relative error would divide by a very small number
      * Mathematical form: |value| < ε
    
    - **Relative Error**: Used when comparing two non-zero values of potentially
      different magnitudes. Appropriate for:
      * Checking if x ≈ y where both are far from zero
      * When values span multiple orders of magnitude
      * Mathematical form: |x - y| / max(|x|, |y|) < ε
    
    Parameters:
    ----------
    value : float
        The numerical value to check against zero
    epsilon : float, optional (default=None)
        The tolerance threshold. If None, uses calculated machine epsilon.
        Values with |value| < epsilon are considered effectively zero.
        Common choices:
        - Machine epsilon: Hardware-specific precision limit
        - 1e-15: Strict tolerance for double precision (~16 decimal digits)
        - 1e-12: Moderate tolerance
        - 1e-9: Loose tolerance for less sensitive applications
    
    Returns:
    -------
    bool
        True if |value| < epsilon (value is effectively zero)
        False otherwise
    
    Computational Complexity:
    ------------------------
    Time: O(1) - Single absolute value and comparison operation
    Space: O(1) - No additional memory allocation
    
    Examples:
    --------
    >>> is_effectively_zero(0.0)
    True
    >>> is_effectively_zero(1e-16)
    True
    >>> is_effectively_zero(1e-14)
    True
    >>> is_effectively_zero(1e-10)
    False
    >>> is_effectively_zero(-2.220446049250313e-16)
    True
    """
    if epsilon is None:
        epsilon = calculate_machine_epsilon()
    return abs(value) < epsilon


def calculate_relative_error(computed_value, expected_value, epsilon=None):
    """
    Calculate the relative error between a computed value and expected value.
    
    Relative error is used to compare two non-zero values and is scale-invariant,
    making it suitable for comparing values across different orders of magnitude.
    
    Mathematical Definition:
    -----------------------
    Relative Error = |computed - expected| / max(|computed|, |expected|)
    
    We use max(|computed|, |expected|) in the denominator to handle cases where
    one value might be zero or very small, providing a symmetric measure.
    
    When to Use Relative vs Absolute Error:
    ---------------------------------------
    - **Use Relative Error when**:
      * Comparing two non-zero values that may differ in magnitude
      * You want scale-invariant error measurement
      * Values are far from zero (e.g., |value| >> machine_epsilon)
      * Example: Comparing 1000.1 vs 1000.0 (relative error ≈ 0.0001)
    
    - **Use Absolute Error when**:
      * Comparing to zero or very small values
      * The expected magnitude is known and bounded
      * Relative error would require division by very small numbers
      * Example: Checking if |x| < 1e-15
    
    Special Case - Comparing to Zero:
    --------------------------------
    When expected_value = 0.0, relative error is undefined (division by zero).
    In this case, we fall back to absolute error: |computed_value - 0| = |computed_value|
    and check if it's less than epsilon.
    
    Parameters:
    ----------
    computed_value : float
        The computed or measured value
    expected_value : float
        The expected or reference value
    epsilon : float, optional (default=None)
        Threshold for considering denominator as zero. If None, uses machine epsilon.
    
    Returns:
    -------
    float
        The relative error as a non-negative float.
        Returns absolute error if both values are near zero.
    
    Computational Complexity:
    ------------------------
    Time: O(1) - Basic arithmetic operations
    Space: O(1) - No additional memory allocation
    
    Examples:
    --------
    >>> calculate_relative_error(1.001, 1.0)
    0.0009995...
    >>> calculate_relative_error(100.1, 100.0)
    0.0009995...
    >>> calculate_relative_error(1e-16, 0.0)  # Falls back to absolute error
    1e-16
    """
    if epsilon is None:
        epsilon = calculate_machine_epsilon()
    
    absolute_diff = abs(computed_value - expected_value)
    max_magnitude = max(abs(computed_value), abs(expected_value))
    
    if max_magnitude < epsilon:
        return absolute_diff
    
    return absolute_diff / max_magnitude


def analyze_expression():
    """
    Analyze the numerical precision of the expression: |3.0 * (4.0 / 3.0 - 1) - 1|
    
    This function computes the expression step-by-step and demonstrates the
    accumulation of floating-point errors through a sequence of arithmetic
    operations.
    
    Mathematical Steps:
    ------------------
    Step 1: division = 4.0 / 3.0
    Step 2: subtraction = division - 1
    Step 3: multiplication = 3.0 * subtraction
    Step 4: final_subtraction = multiplication - 1
    Step 5: result = |final_subtraction|
    
    Returns:
    -------
    float
        The absolute value of the final result, demonstrating floating-point error
    """
    division = 4.0 / 3.0
    subtraction = division - 1.0
    multiplication = 3.0 * subtraction
    final_subtraction = multiplication - 1.0
    result = abs(final_subtraction)
    
    return result


def main():
    """
    Main execution function to demonstrate numerical precision analysis.
    
    Performs the following:
    1. Calculates machine epsilon for the current hardware
    2. Calculates the test expression
    3. Displays result with high precision (20 decimal places)
    4. Computes both absolute and relative error
    5. Checks if the result is effectively zero using calculated epsilon
    6. Provides interpretation of the results
    """
    print("=" * 70)
    print("Lecture 01 - Exercise 1: Numerical Precision Analysis (Refactored)")
    print("=" * 70)
    print()
    
    machine_eps = calculate_machine_epsilon()
    unit_roundoff = get_unit_roundoff()
    
    print("Step 1: Calculate Machine Epsilon")
    print("-" * 70)
    print(f"Machine Epsilon (ε_machine): {machine_eps:.20e}")
    print(f"Unit Roundoff (ε_m / 2):     {unit_roundoff:.20e}")
    print()
    print("This is the smallest value where (1.0 + ε_machine) > 1.0")
    print("and represents the fundamental precision limit of this system.")
    print()
    
    print("Step 2: Analyze Test Expression")
    print("-" * 70)
    print("Expression: |3.0 * (4.0 / 3.0 - 1) - 1|")
    print()
    print("Theoretical result: 0.0")
    print("(Since 3 * (4/3 - 1) = 3 * 1/3 = 1, so 1 - 1 = 0)")
    print()
    
    result = analyze_expression()
    expected = 0.0
    
    print(f"Computed result with 20 decimal places: {result:.20f}")
    print()
    
    print("Step 3: Error Analysis")
    print("-" * 70)
    
    absolute_error = abs(result - expected)
    relative_error = calculate_relative_error(result, expected, epsilon=machine_eps)
    
    print(f"Absolute Error: |computed - expected| = {absolute_error:.20e}")
    print(f"                = |{result:.2e} - {expected:.1f}|")
    print(f"                = {absolute_error:.20e}")
    print()
    
    if abs(expected) < machine_eps:
        print(f"Relative Error: Not applicable (expected value ≈ 0)")
        print(f"                Using absolute error for comparison to zero.")
    else:
        print(f"Relative Error: |computed - expected| / max(|computed|, |expected|)")
        print(f"                = {relative_error:.20e}")
    print()
    
    print("Step 4: Epsilon-Based Comparison")
    print("-" * 70)
    print("The result is NOT exactly 0.0 due to binary floating-point")
    print("representation errors (IEEE 754 standard).")
    print()
    print("Key issues:")
    print("  1. The fraction 1/3 has no exact binary representation")
    print("     (infinite binary: 0.010101... in base-2)")
    print("  2. Each operation introduces small rounding errors")
    print("  3. Errors accumulate through the computation chain")
    print("  4. The final result is approximately 2.22e-16 (near machine epsilon)")
    print()
    
    is_zero = is_effectively_zero(result, epsilon=machine_eps)
    
    print(f"Is result effectively zero (|result| < ε_machine)? {is_zero}")
    print()
    
    if is_zero:
        print(f"✓ Result is within tolerance: |{result:.2e}| < {machine_eps:.2e}")
        print("  The value is numerically indistinguishable from zero")
        print("  for practical computational purposes.")
    else:
        print(f"✗ Result exceeds tolerance: |{result:.2e}| >= {machine_eps:.2e}")
    
    print()
    print("Summary of Comparison Methods:")
    print("-" * 70)
    print("• Absolute Error: |value| < ε")
    print("  - Use when comparing to zero or small values")
    print("  - Appropriate for this test case (expected = 0.0)")
    print()
    print("• Relative Error: |x - y| / max(|x|, |y|) < ε")
    print("  - Use when comparing non-zero values")
    print("  - Scale-invariant across orders of magnitude")
    print()
    print("=" * 70)
    print("Conclusion: Always use epsilon-based comparisons in numerical")
    print("computing. Never use exact equality (==) for floating-point values!")
    print("Use machine epsilon for hardware-specific precision limits.")
    print("=" * 70)


if __name__ == "__main__":
    main()
