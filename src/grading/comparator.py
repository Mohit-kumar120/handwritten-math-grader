# src/grading/comparator.py
import sympy as sp
from typing import Tuple, Dict, Any

class MathAnswerComparator:
    def __init__(self):
        self.tolerance = 1e-10
    
    def compare_expressions(self, student_expr: sp.Expr, 
                          correct_expr: sp.Expr) -> Dict[str, Any]:
        """Compare student answer with correct solution"""
        
        results = {
            'is_correct': False,
            'score': 0.0,
            'feedback': '',
            'partial_credit': 0.0,
            'error_type': None
        }
        
        try:
            # Simplify both expressions
            simplified_student = sp.simplify(student_expr)
            simplified_correct = sp.simplify(correct_expr)
            
            # Check if expressions are equivalent
            difference = sp.simplify(simplified_student - simplified_correct)
            
            if difference == 0:
                results['is_correct'] = True
                results['score'] = 1.0
                results['feedback'] = "Correct answer!"
            else:
                # Check for partial credit
                results.update(self._analyze_partial_credit(
                    simplified_student, simplified_correct, difference
                ))
        
        except Exception as e:
            results['error_type'] = 'parsing_error'
            results['feedback'] = f"Could not parse expression: {str(e)}"
        
        return results
    
    def _analyze_partial_credit(self, student: sp.Expr, correct: sp.Expr, 
                               diff: sp.Expr) -> Dict[str, Any]:
        """Analyze student work for partial credit"""
        partial_results = {
            'is_correct': False,
            'score': 0.0,
            'feedback': '',
            'partial_credit': 0.0,
            'error_type': None
        }
        
        # Check if it's just a sign error
        if sp.simplify(student + correct) == 0:
            partial_results['partial_credit'] = 0.7
            partial_results['error_type'] = 'sign_error'
            partial_results['feedback'] = "Almost correct! Check your signs."
        
        # Check if coefficients are wrong but structure is right
        elif self._same_structure(student, correct):
            partial_results['partial_credit'] = 0.5
            partial_results['error_type'] = 'coefficient_error'
            partial_results['feedback'] = "Right approach but check your calculations."
        
        # Check if it's a computational error
        elif self._computational_error(student, correct):
            partial_results['partial_credit'] = 0.3
            partial_results['error_type'] = 'computational_error'
            partial_results['feedback'] = "Method is correct but check your arithmetic."
        
        else:
            partial_results['error_type'] = 'conceptual_error'
            partial_results['feedback'] = "Incorrect approach. Review the concept."
        
        partial_results['score'] = partial_results['partial_credit']
        return partial_results
