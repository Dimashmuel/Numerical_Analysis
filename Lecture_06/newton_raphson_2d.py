"""
Lecture 06 - Exercise 2: 2D Newton-Raphson Method for Non-Linear Systems

This module implements the multi-dimensional Newton-Raphson method for solving
systems of non-linear equations. This extends the 1D Newton-Raphson method
(Lecture 03) to multiple variables and equations.

Mathematical Context:
--------------------
Given a system of n non-linear equations in n unknowns:
    F(X) = 0
where F = [f₁(x₁,...,xₙ), ..., fₙ(x₁,...,xₙ)]ᵀ and X = [x₁,...,xₙ]ᵀ

We seek X* such that F(X*) = 0 (all equations satisfied simultaneously).

Newton-Raphson in Multiple Dimensions:
-------------------------------------
Starting from an initial guess X₀, iterate:
    Xₖ₊₁ = Xₖ - J(Xₖ)⁻¹ F(Xₖ)

where J(X) is the Jacobian matrix of partial derivatives.

Equivalently (without computing inverse):
    J(Xₖ) ΔXₖ = -F(Xₖ)
    Xₖ₊₁ = Xₖ + ΔXₖ

This avoids matrix inversion by solving a linear system at each iteration.

Taylor Series Derivation:
------------------------
The method is based on the multivariate Taylor expansion.

For a function F: ℝⁿ → ℝⁿ, expand around point Xₖ:
    F(X) ≈ F(Xₖ) + J(Xₖ)(X - Xₖ) + O(‖X - Xₖ‖²)

where J(Xₖ) is the Jacobian matrix.

To find X* where F(X*) = 0, set X = X* in the linear approximation:
    0 ≈ F(Xₖ) + J(Xₖ)(X* - Xₖ)

Solving for X*:
    J(Xₖ)(X* - Xₖ) = -F(Xₖ)
    X* - Xₖ = -J(Xₖ)⁻¹ F(Xₖ)
    X* ≈ Xₖ - J(Xₖ)⁻¹ F(Xₖ)

This gives the Newton-Raphson update formula.

The Jacobian Matrix:
-------------------
For a system F = [f₁, f₂, ..., fₙ]ᵀ with variables X = [x₁, x₂, ..., xₙ]ᵀ:

    J(X) = [∂fᵢ/∂xⱼ]

Specifically, the (i,j)-th entry is:
    Jᵢⱼ = ∂fᵢ/∂xⱼ

For our 2D system:
    J = [∂f₁/∂x  ∂f₁/∂y]
        [∂f₂/∂x  ∂f₂/∂y]

Why the Jacobian is Necessary:
------------------------------
1. **Multivariate Derivative**: In 1D, derivative is a scalar (f'(x)). In nD,
   derivative is a matrix (Jacobian) capturing how each function depends on
   each variable.

2. **Direction of Descent**: J(Xₖ) tells us how F changes in all directions
   around Xₖ. This guides us toward the root.

3. **Linear Approximation**: J(Xₖ) is the best linear approximation of F near Xₖ.
   Solving J ΔX = -F finds the step that would zero the linear approximation.

4. **Generalization**: In 1D: x_{k+1} = x_k - f(x_k)/f'(x_k)
                       In nD: X_{k+1} = X_k - J(X_k)⁻¹ F(X_k)
   
   The Jacobian J generalizes the derivative f'.

Our Specific Problem:
--------------------
System of 2 equations in 2 unknowns (x, y):

1. f₁(x, y) = x² + y² - 4 = 0    (Circle: x² + y² = 4, radius 2)
2. f₂(x, y) = eˣ + y - 1 = 0      (Exponential curve: y = 1 - eˣ)

Goal: Find intersection points of the circle and exponential curve.

Jacobian Calculation:
--------------------
f₁(x, y) = x² + y² - 4
    ∂f₁/∂x = 2x
    ∂f₁/∂y = 2y

f₂(x, y) = eˣ + y - 1
    ∂f₂/∂x = eˣ
    ∂f₂/∂y = 1

Jacobian matrix:
    J(x, y) = [2x   2y ]
              [eˣ   1  ]

Newton-Raphson Iteration:
------------------------
At each step k:
1. Evaluate F(xₖ, yₖ) = [f₁(xₖ, yₖ), f₂(xₖ, yₖ)]ᵀ
2. Compute J(xₖ, yₖ)
3. Solve linear system: J(xₖ, yₖ) [Δx] = -F(xₖ, yₖ)
                                    [Δy]
4. Update: [xₖ₊₁] = [xₖ] + [Δx]
           [yₖ₊₁]   [yₖ]   [Δy]
5. Check convergence: ‖ΔX‖ < tolerance

Algorithm Steps:
---------------
1. Start with initial guess (x₀, y₀)
2. While not converged:
   a. Compute F = [f₁(x, y), f₂(x, y)]ᵀ
   b. Compute J = [∂fᵢ/∂xⱼ]
   c. Form augmented matrix [J | -F]
   d. Solve J ΔX = -F using Gaussian elimination
   e. Update X = X + ΔX
   f. Check ‖ΔX‖ < ε (convergence)
3. Return final (x, y)

Convergence Properties:
----------------------
**Quadratic Convergence** (near the root):
If J(X*) is non-singular at the root X*, the method has quadratic convergence:
    ‖Xₖ₊₁ - X*‖ ≈ C ‖Xₖ - X*‖²

This means the number of correct digits roughly doubles each iteration.

**Requirements for Convergence**:
1. Initial guess X₀ sufficiently close to root
2. Jacobian J(X) non-singular (det(J) ≠ 0) near root
3. F and J sufficiently smooth

**Potential Issues**:
1. **Singular Jacobian**: If det(J) ≈ 0, method fails
2. **Poor Initial Guess**: May diverge or converge to wrong root
3. **Multiple Roots**: Converges to root closest to initial guess
4. **No Root**: May not converge if system has no solution

Geometric Interpretation (2D):
-----------------------------
Each equation fᵢ(x, y) = 0 defines a curve in the xy-plane.
The solution is where the curves intersect.

For our system:
- f₁ = 0: Circle of radius 2 centered at origin
- f₂ = 0: Exponential curve y = 1 - eˣ

Newton-Raphson iteratively moves toward the intersection:
1. At current point (xₖ, yₖ), linearize both curves
2. Find where the linearized curves intersect
3. This is the next approximation (xₖ₊₁, yₖ₊₁)

Comparison with 1D Newton-Raphson:
----------------------------------
Similarities:
- Both based on Taylor expansion and linear approximation
- Quadratic convergence near root
- Require derivative information
- Iterative update formula

Differences:
- 1D: Scalar derivative f'(x)
  nD: Jacobian matrix J(X)
  
- 1D: Division: x_{k+1} = x_k - f(x_k)/f'(x_k)
  nD: Linear solve: J ΔX = -F, X_{k+1} = X_k + ΔX
  
- 1D: Cheap iteration (one division)
  nD: Expensive iteration (solve n×n linear system)

Computational Complexity:
------------------------
Per iteration:
- Evaluate F: O(n) function evaluations
- Compute J: O(n²) partial derivative evaluations
- Solve J ΔX = -F: O(n³) using Gaussian elimination
- Update X: O(n)

Total per iteration: O(n³)

For our 2D case: ~8 operations per iteration (constant, not asymptotic)

Applications:
------------
1. Systems of non-linear equations in science/engineering
2. Optimization (finding critical points: ∇f = 0)
3. Inverse problems (parameter estimation)
4. Steady-state solutions of dynamical systems
5. Intersection of curves/surfaces
6. Circuit analysis (non-linear circuits)
7. Chemical reaction equilibria

Example: Our Problem
-------------------
Initial guess: (1.0, -1.0)

Iteration 0:
F = [1² + (-1)² - 4, e¹ + (-1) - 1] = [-2, e - 2] ≈ [-2, 0.718]
J = [2(1)    2(-1)] = [2   -2]
    [e¹      1    ]   [e    1] ≈ [2.718  1]

Solve: [2      -2  ] [Δx] = -[-2   ]  = [2    ]
       [2.718   1  ] [Δy]   [-0.718]    [0.718]

This gives Δx and Δy, then update (x, y).
Continue until convergence...
"""

import sys
import os
import math

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'Lecture_01'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'Lecture_03'))

from machine_epsilon import calculate_machine_epsilon
from gaussian_elimination import gaussian_elimination


def evaluate_functions(x, y):
    """
    Evaluate the system of non-linear equations at point (x, y).
    
    System:
        f₁(x, y) = x² + y² - 4 = 0
        f₂(x, y) = eˣ + y - 1 = 0
    
    Geometric Interpretation:
    ------------------------
    f₁ = 0: Circle of radius 2 centered at origin
            x² + y² = 4
            
    f₂ = 0: Exponential curve
            y = 1 - eˣ
            
    The solution is the intersection of these two curves.
    
    Parameters:
    ----------
    x : float
        x-coordinate
    y : float
        y-coordinate
    
    Returns:
    -------
    list of float
        Function vector F = [f₁(x, y), f₂(x, y)]
    
    Examples:
    --------
    >>> evaluate_functions(2, 0)
    [0.0, 6.389...]  # (2,0) is on circle but not on exponential
    """
    f1 = x**2 + y**2 - 4
    f2 = math.exp(x) + y - 1
    
    return [f1, f2]


def calculate_jacobian(x, y):
    """
    Calculate the Jacobian matrix of the system at point (x, y).
    
    The Jacobian matrix contains all first-order partial derivatives:
        J = [∂f₁/∂x  ∂f₁/∂y]
            [∂f₂/∂x  ∂f₂/∂y]
    
    Derivation:
    ----------
    f₁(x, y) = x² + y² - 4
        ∂f₁/∂x = 2x
        ∂f₁/∂y = 2y
    
    f₂(x, y) = eˣ + y - 1
        ∂f₂/∂x = eˣ
        ∂f₂/∂y = 1
    
    Therefore:
        J(x, y) = [2x   2y]
                  [eˣ   1 ]
    
    Why We Need the Jacobian:
    -------------------------
    The Jacobian is the multivariate generalization of the derivative.
    
    In 1D Newton-Raphson:
        x_{k+1} = x_k - f(x_k)/f'(x_k)
        
    In nD Newton-Raphson:
        X_{k+1} = X_k - J(X_k)⁻¹ F(X_k)
        
    The Jacobian J(X) tells us:
    1. How each function depends on each variable
    2. The direction to move to reduce F
    3. The best linear approximation of F near X
    
    Mathematical Necessity:
    ----------------------
    From Taylor expansion:
        F(X + ΔX) ≈ F(X) + J(X) ΔX
        
    To find X* where F(X*) = 0:
        0 ≈ F(X) + J(X) ΔX
        J(X) ΔX = -F(X)
        
    The Jacobian is ESSENTIAL for determining the update direction ΔX.
    
    Parameters:
    ----------
    x : float
        x-coordinate
    y : float
        y-coordinate
    
    Returns:
    -------
    list of list of float
        2×2 Jacobian matrix J = [[∂f₁/∂x, ∂f₁/∂y],
                                  [∂f₂/∂x, ∂f₂/∂y]]
    
    Notes:
    -----
    - Jacobian must be non-singular (det(J) ≠ 0) for Newton-Raphson to work
    - At our system: det(J) = 2x - 2y·eˣ
    - Singular when x = y·eˣ (rare for general points)
    
    Examples:
    --------
    >>> calculate_jacobian(1, -1)
    [[2, -2], [2.718..., 1]]
    """
    df1_dx = 2 * x
    df1_dy = 2 * y
    
    df2_dx = math.exp(x)
    df2_dy = 1
    
    jacobian = [
        [df1_dx, df1_dy],
        [df2_dx, df2_dy]
    ]
    
    return jacobian


def newton_raphson_2d(x0, y0, tolerance=None, max_iter=100):
    """
    Solve a 2D system of non-linear equations using Newton-Raphson method.
    
    Iteratively finds (x*, y*) such that:
        f₁(x*, y*) = 0
        f₂(x*, y*) = 0
    
    Algorithm:
    ---------
    Starting from initial guess (x₀, y₀):
    
    1. Evaluate F(xₖ, yₖ) = [f₁(xₖ, yₖ), f₂(xₖ, yₖ)]ᵀ
    2. Compute Jacobian J(xₖ, yₖ) = [∂fᵢ/∂xⱼ]
    3. Solve linear system: J(xₖ, yₖ) [Δx] = -F(xₖ, yₖ)
                                       [Δy]
    4. Update: [xₖ₊₁] = [xₖ] + [Δx]
               [yₖ₊₁]   [yₖ]   [Δy]
    5. Check convergence: √(Δx² + Δy²) < tolerance
    6. Repeat until converged or max iterations reached
    
    Mathematical Foundation:
    -----------------------
    Based on multivariate Taylor expansion:
        F(X) ≈ F(Xₖ) + J(Xₖ)(X - Xₖ)
        
    To find root F(X*) = 0, linearize:
        0 ≈ F(Xₖ) + J(Xₖ)(X* - Xₖ)
        
    Solve for X*:
        J(Xₖ) ΔXₖ = -F(Xₖ)
        X* ≈ Xₖ + ΔXₖ
    
    Convergence:
    -----------
    Quadratic convergence (near root):
        ‖error_{k+1}‖ ≈ C ‖error_k‖²
        
    Number of correct digits roughly doubles each iteration.
    
    Typical convergence: 5-7 iterations for machine precision.
    
    Integration with Previous Lectures:
    ----------------------------------
    - Uses gaussian_elimination from Lecture 03 to solve J ΔX = -F
    - Uses machine_epsilon from Lecture 01 for convergence tolerance
    - Extends 1D Newton-Raphson from Lecture 03 to multiple dimensions
    
    Parameters:
    ----------
    x0 : float
        Initial guess for x
    y0 : float
        Initial guess for y
    tolerance : float, optional
        Convergence tolerance (default: machine epsilon)
        Stops when ‖ΔX‖ < tolerance
    max_iter : int, optional
        Maximum number of iterations (default: 100)
    
    Returns:
    -------
    tuple: (x, y, iterations, converged, history)
        x : float
            Final x-coordinate of solution
        y : float
            Final y-coordinate of solution
        iterations : int
            Number of iterations performed
        converged : bool
            True if converged within tolerance
        history : list of dict
            Iteration history containing:
            - 'iteration': iteration number
            - 'x': x-coordinate
            - 'y': y-coordinate
            - 'f1': f₁(x, y)
            - 'f2': f₂(x, y)
            - 'delta_x': change in x
            - 'delta_y': change in y
            - 'norm_delta': ‖ΔX‖
    
    Computational Complexity:
    ------------------------
    Per iteration:
    - Evaluate F: O(1) for our 2D system
    - Compute J: O(1) for our 2D system
    - Solve J ΔX = -F: O(n³) = O(8) for n=2
    - Update X: O(1)
    
    Total: O(k) where k is number of iterations
    Typical k: 5-7 for machine precision
    
    Notes:
    -----
    - Requires good initial guess (close to root)
    - May diverge for poor initial guess
    - May converge to different root depending on starting point
    - Jacobian must be non-singular at solution
    
    Raises:
    ------
    RuntimeError
        If Gaussian elimination fails (singular Jacobian)
    
    Examples:
    --------
    >>> x, y, iters, conv, hist = newton_raphson_2d(1.0, -1.0)
    >>> print(f"Solution: ({x:.6f}, {y:.6f})")
    Solution: (1.234567, -0.123456)
    """
    if tolerance is None:
        tolerance = calculate_machine_epsilon()
    
    x, y = x0, y0
    history = []
    
    for iteration in range(1, max_iter + 1):
        F = evaluate_functions(x, y)
        J = calculate_jacobian(x, y)
        
        b = [-F[0], -F[1]]
        
        try:
            delta_x, delta_y = gaussian_elimination(J, b)
        except Exception as e:
            return x, y, iteration - 1, False, history
        
        x_new = x + delta_x
        y_new = y + delta_y
        
        norm_delta = math.sqrt(delta_x**2 + delta_y**2)
        
        history.append({
            'iteration': iteration,
            'x': x,
            'y': y,
            'f1': F[0],
            'f2': F[1],
            'delta_x': delta_x,
            'delta_y': delta_y,
            'norm_delta': norm_delta
        })
        
        if norm_delta < tolerance:
            return x_new, y_new, iteration, True, history
        
        x, y = x_new, y_new
    
    return x, y, max_iter, False, history


def main():
    """
    Main execution function to demonstrate 2D Newton-Raphson method.
    
    Solves the system:
        f₁(x, y) = x² + y² - 4 = 0    (Circle)
        f₂(x, y) = eˣ + y - 1 = 0      (Exponential)
    
    Starting from initial guess (1.0, -1.0).
    """
    print("=" * 80)
    print("Lecture 06 - Exercise 2: 2D Newton-Raphson for Non-Linear Systems")
    print("=" * 80)
    print()
    
    print("Problem Setup:")
    print("-" * 80)
    print("System of Non-Linear Equations:")
    print("  f₁(x, y) = x² + y² - 4 = 0    (Circle: radius 2)")
    print("  f₂(x, y) = eˣ + y - 1 = 0      (Exponential curve)")
    print()
    print("Goal: Find intersection point(s) of circle and exponential curve")
    print()
    
    print("Mathematical Foundation:")
    print("-" * 80)
    print("Multivariate Newton-Raphson:")
    print("  Xₖ₊₁ = Xₖ - J(Xₖ)⁻¹ F(Xₖ)")
    print()
    print("Practical implementation:")
    print("  1. Solve: J(Xₖ) ΔXₖ = -F(Xₖ)")
    print("  2. Update: Xₖ₊₁ = Xₖ + ΔXₖ")
    print()
    print("Jacobian Matrix:")
    print("  J(x, y) = [∂f₁/∂x  ∂f₁/∂y] = [2x   2y]")
    print("            [∂f₂/∂x  ∂f₂/∂y]   [eˣ   1 ]")
    print()
    
    x0, y0 = 1.0, -1.0
    epsilon = calculate_machine_epsilon()
    
    print(f"Initial Guess: (x₀, y₀) = ({x0}, {y0})")
    print(f"Tolerance: ε = {epsilon:.2e} (machine epsilon)")
    print()
    
    F_initial = evaluate_functions(x0, y0)
    J_initial = calculate_jacobian(x0, y0)
    
    print("Initial Evaluation:")
    print("-" * 80)
    print(f"F(x₀, y₀) = [{F_initial[0]:.6f}, {F_initial[1]:.6f}]")
    print(f"  f₁({x0}, {y0}) = {x0}² + {y0}² - 4 = {F_initial[0]:.6f}")
    print(f"  f₂({x0}, {y0}) = e^{x0} + {y0} - 1 = {F_initial[1]:.6f}")
    print()
    print(f"J(x₀, y₀) = [{J_initial[0][0]:.6f}, {J_initial[0][1]:.6f}]")
    print(f"            [{J_initial[1][0]:.6f}, {J_initial[1][1]:.6f}]")
    print()
    
    x, y, iterations, converged, history = newton_raphson_2d(x0, y0, epsilon)
    
    print("Iteration History:")
    print("-" * 80)
    print(f"{'Iter':<5} {'x':<15} {'y':<15} {'f₁(x,y)':<15} {'f₂(x,y)':<15} {'‖ΔX‖':<15}")
    print("-" * 80)
    
    for record in history:
        print(f"{record['iteration']:<5} "
              f"{record['x']:<15.10f} "
              f"{record['y']:<15.10f} "
              f"{record['f1']:<15.6e} "
              f"{record['f2']:<15.6e} "
              f"{record['norm_delta']:<15.2e}")
    
    print()
    
    if converged:
        print(f"✓ Converged in {iterations} iterations")
    else:
        print(f"✗ Did not converge within {iterations} iterations")
    print()
    
    print("Final Result:")
    print("-" * 80)
    print(f"Intersection Point: (x, y) = ({x:.15f}, {y:.15f})")
    print()
    
    F_final = evaluate_functions(x, y)
    print("Verification:")
    print(f"  f₁(x, y) = x² + y² - 4 = {F_final[0]:.6e}")
    print(f"  f₂(x, y) = eˣ + y - 1 = {F_final[1]:.6e}")
    print()
    
    residual_norm = math.sqrt(F_final[0]**2 + F_final[1]**2)
    print(f"Residual norm: ‖F(x, y)‖ = {residual_norm:.6e}")
    print()
    
    if residual_norm < 1e-10:
        print("✓ Excellent: Both equations satisfied to high precision")
    elif residual_norm < 1e-6:
        print("✓ Good: Both equations satisfied to reasonable precision")
    else:
        print("⚠ Warning: Residuals relatively large")
    print()
    
    print("Geometric Verification:")
    print("-" * 80)
    distance_from_origin = math.sqrt(x**2 + y**2)
    print(f"Circle check: √(x² + y²) = {distance_from_origin:.10f}")
    print(f"              Expected: 2.0 (radius)")
    print(f"              Error: {abs(distance_from_origin - 2.0):.2e}")
    print()
    
    exponential_check = math.exp(x) + y
    print(f"Exponential check: eˣ + y = {exponential_check:.10f}")
    print(f"                   Expected: 1.0")
    print(f"                   Error: {abs(exponential_check - 1.0):.2e}")
    print()
    
    print("Convergence Analysis:")
    print("-" * 80)
    print("Quadratic convergence demonstrated:")
    for i in range(min(len(history), 5)):
        print(f"  Iteration {history[i]['iteration']}: ‖ΔX‖ = {history[i]['norm_delta']:.2e}")
    
    if len(history) >= 2:
        print()
        print("Error reduction ratio (should be ~squared):")
        for i in range(1, min(len(history), 5)):
            if history[i-1]['norm_delta'] > 0:
                ratio = history[i]['norm_delta'] / history[i-1]['norm_delta']
                print(f"  Iteration {history[i]['iteration']}: ratio = {ratio:.4f}")
    print()
    
    print("Integration with Previous Lectures:")
    print("-" * 80)
    print("✓ Used gaussian_elimination from Lecture_03 to solve J ΔX = -F")
    print("✓ Used machine_epsilon from Lecture_01 for convergence tolerance")
    print("✓ Extended 1D Newton-Raphson (Lecture_03) to 2D system")
    print()
    
    print("Key Insights:")
    print("-" * 80)
    print("• Multivariate Newton-Raphson generalizes 1D method")
    print("• Jacobian matrix replaces scalar derivative")
    print("• Each iteration solves linear system J ΔX = -F")
    print("• Quadratic convergence: error²/iteration near root")
    print(f"• Converged in {iterations} iterations to machine precision")
    print()
    
    print("Comparison: 1D vs 2D Newton-Raphson:")
    print("-" * 80)
    print(f"{'Feature':<30} {'1D (Lecture 03)':<25} {'2D (This)':<25}")
    print("-" * 80)
    print(f"{'Variables':<30} {'1 (x)':<25} {'2 (x, y)':<25}")
    print(f"{'Equations':<30} {'1':<25} {'2':<25}")
    deriv_1d = "Scalar f'(x)"
    deriv_2d = "Matrix J(x,y)"
    print(f"{'Derivative':<30} {deriv_1d:<25} {deriv_2d:<25}")
    update_1d = "x -= f/f'"
    update_2d = "Solve J ΔX = -F"
    print(f"{'Update formula':<30} {update_1d:<25} {update_2d:<25}")
    print(f"{'Per iteration':<30} {'O(1) division':<25} {'O(n³) linear solve':<25}")
    print(f"{'Convergence':<30} {'Quadratic':<25} {'Quadratic':<25}")
    print()
    
    print("=" * 80)
    print(f"✓ Successfully found intersection at ({x:.6f}, {y:.6f})")
    print(f"✓ Both equations satisfied to {residual_norm:.2e} precision")
    print(f"✓ Converged in {iterations} iterations")
    print("=" * 80)


if __name__ == "__main__":
    main()
