"""
Lecture 01 - Machine Epsilon Calculation

This module implements the manual calculation of machine epsilon (unit roundoff)
for the current hardware's floating-point representation system.

Mathematical Context:
--------------------
Machine epsilon (ε_machine) is the smallest positive floating-point number such
that (1.0 + ε_machine) is distinguishable from 1.0 in the computer's arithmetic.

More precisely, we seek the smallest value eps where:
    fl(1.0 + eps) > 1.0

where fl() represents the floating-point representation.

Unit Roundoff:
-------------
The "unit roundoff" is defined as ε_machine / 2, which represents the maximum
relative error that can occur when rounding a real number to the nearest
floating-point representation.

For IEEE 754 double precision (64-bit):
- Machine epsilon ≈ 2.220446049250313e-16
- Unit roundoff ≈ 1.1102230246251565e-16

This value is fundamental to understanding the limitations of floating-point
arithmetic and is crucial for designing numerically stable algorithms.

References:
----------
- Unit roundoff represents the relative precision of floating-point arithmetic
- This is the theoretical bound on the relative error introduced by rounding
- All numerical algorithms must account for this fundamental limitation
"""


def calculate_machine_epsilon():
    """
    Calculate the machine epsilon using an iterative halving algorithm.
    
    This function implements a manual calculation of machine epsilon without
    using any high-level library functions. It finds the smallest positive
    floating-point number eps such that (1.0 + eps) > 1.0.
    
    Algorithm:
    ---------
    1. Start with eps = 1.0
    2. While (1.0 + eps/2.0) > 1.0:
    3.     eps = eps / 2.0
    4. Return eps (the first value where halving makes it indistinguishable)
    
    Mathematical Explanation:
    ------------------------
    We iteratively halve the candidate epsilon value. At each step, we test
    whether adding half of the current epsilon to 1.0 produces a result
    distinguishable from 1.0:
    
    - If (1.0 + eps/2.0) > 1.0: The halved value is still distinguishable,
      so we update eps = eps/2.0 and continue
    - If (1.0 + eps/2.0) == 1.0: The halved value is too small to be
      represented, so the current eps is the machine epsilon
    
    Why This Works:
    ---------------
    In IEEE 754 floating-point representation, numbers are stored with finite
    precision. The spacing between representable numbers near 1.0 is exactly
    machine epsilon. When eps/2.0 becomes smaller than this spacing, the
    addition (1.0 + eps/2.0) rounds back to 1.0 due to the finite precision.
    
    Unit Roundoff Interpretation:
    ----------------------------
    The returned value represents the machine epsilon, which is twice the unit
    roundoff. The unit roundoff (ε_machine / 2) is the maximum relative error
    in rounding a real number to the nearest floating-point number:
    
        |fl(x) - x| / |x| ≤ unit_roundoff = ε_machine / 2
    
    This is the fundamental precision limit of the floating-point system.
    
    Returns:
    -------
    float
        The machine epsilon for the current hardware/software floating-point
        implementation. For IEEE 754 double precision, this is approximately
        2.220446049250313e-16.
    
    Computational Complexity:
    ------------------------
    Time: O(log(1/ε_machine)) ≈ O(53) for double precision
          (approximately 53 iterations for 64-bit doubles)
    Space: O(1) - Only stores a few scalar values
    
    Examples:
    --------
    >>> eps = calculate_machine_epsilon()
    >>> print(f"Machine epsilon: {eps:.20e}")
    Machine epsilon: 2.22044604925031308085e-16
    >>> print(f"1.0 + eps > 1.0: {(1.0 + eps) > 1.0}")
    1.0 + eps > 1.0: True
    >>> print(f"1.0 + eps/2.0 > 1.0: {(1.0 + eps/2.0) > 1.0}")
    1.0 + eps/2.0 > 1.0: False
    """
    eps = 1.0
    
    while (1.0 + eps / 2.0) > 1.0:
        eps = eps / 2.0
    
    return eps


def get_unit_roundoff():
    """
    Calculate the unit roundoff (machine epsilon / 2).
    
    The unit roundoff represents the maximum relative error in representing
    a real number in floating-point arithmetic. It is exactly half of the
    machine epsilon.
    
    Mathematical Definition:
    -----------------------
    unit_roundoff = ε_machine / 2
    
    where ε_machine is the machine epsilon (smallest eps with 1+eps > 1).
    
    Significance:
    ------------
    The unit roundoff u satisfies:
        |fl(x) - x| / |x| ≤ u
    
    for any real number x within the representable range, where fl(x) is the
    floating-point representation of x obtained by rounding to the nearest
    floating-point number.
    
    Returns:
    -------
    float
        The unit roundoff for the current floating-point system.
        For IEEE 754 double precision: approximately 1.1102230246251565e-16
    
    Computational Complexity:
    ------------------------
    Time: O(log(1/ε_machine)) - Calls calculate_machine_epsilon()
    Space: O(1)
    """
    return calculate_machine_epsilon() / 2.0


def main():
    """
    Main execution function to demonstrate machine epsilon calculation.
    
    Calculates and displays:
    1. Machine epsilon (ε_machine)
    2. Unit roundoff (ε_machine / 2)
    3. Verification tests
    4. Interpretation and significance
    """
    print("=" * 70)
    print("Machine Epsilon Calculation")
    print("=" * 70)
    print()
    
    eps = calculate_machine_epsilon()
    unit_roundoff = get_unit_roundoff()
    
    print(f"Machine Epsilon (ε_machine):  {eps:.20e}")
    print(f"Unit Roundoff (ε_m / 2):      {unit_roundoff:.20e}")
    print()
    
    print("Verification:")
    print("-" * 70)
    test_1 = 1.0 + eps
    test_2 = 1.0 + eps / 2.0
    
    print(f"1.0 + ε_machine       = {test_1:.20f}")
    print(f"1.0 + ε_machine/2     = {test_2:.20f}")
    print()
    print(f"(1.0 + ε_machine) > 1.0:       {test_1 > 1.0} ✓")
    print(f"(1.0 + ε_machine/2) > 1.0:     {test_2 > 1.0} (rounds to 1.0)")
    print()
    
    print("Interpretation:")
    print("-" * 70)
    print("Machine epsilon represents the gap between 1.0 and the next")
    print("representable floating-point number in the system.")
    print()
    print("Unit roundoff (ε_machine / 2) is the theoretical bound on the")
    print("maximum relative error introduced when rounding any real number")
    print("to its nearest floating-point representation:")
    print()
    print("    |fl(x) - x| / |x| ≤ unit_roundoff")
    print()
    print("This is the fundamental precision limit for all numerical")
    print("computations on this hardware.")
    print()
    print("=" * 70)


if __name__ == "__main__":
    main()
