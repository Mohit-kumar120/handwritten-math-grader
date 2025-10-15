# src/parsing/parser.py
import sympy as sp
from typing import List, Dict, Any

class MathExpressionParser:
    def __init__(self):
        self.symbol_map = {
            'plus': '+',
            'minus': '-',
            'times': '*',
            'div': '/',
            'equals': '=',
            'lparen': '(',
            'rparen': ')',
            'sqrt': 'sqrt',
            'frac': '/',
            'pow': '**',
            # Add more mathematical symbols
        }
    
    def tokens_to_latex(self, tokens: List[str]) -> str:
        """Convert recognized tokens to LaTeX string"""
        latex_expr = ""
        i = 0
        
        while i < len(tokens):
            token = tokens[i]
            
            if token == 'frac' and i + 2 < len(tokens):
                # Handle fractions
                numerator = tokens[i + 1]
                denominator = tokens[i + 2]
                latex_expr += f"\\frac{{{numerator}}}{{{denominator}}}"
                i += 3
            elif token == 'sqrt' and i + 1 < len(tokens):
                # Handle square roots
                operand = tokens[i + 1]
                latex_expr += f"\\sqrt{{{operand}}}"
                i += 2
            elif token == 'pow' and i + 2 < len(tokens):
                # Handle powers
                base = latex_expr.rstrip()  # Get last element
                exponent = tokens[i + 1]
                latex_expr += f"^{{{exponent}}}"
                i += 2
            else:
                # Regular symbols
                latex_expr += self.symbol_map.get(token, token)
                i += 1
        
        return latex_expr
    
    def latex_to_sympy(self, latex_expr: str) -> sp.Expr:
        """Convert LaTeX expression to SymPy expression"""
        try:
            # Use SymPy's LaTeX parser
            sympy_expr = sp.parse_latex(latex_expr)
            return sympy_expr
        except:
            # Fallback to string parsing
            return self._parse_string_expression(latex_expr)
    
    def _parse_string_expression(self, expr_str: str) -> sp.Expr:
        """Fallback parser for mathematical expressions"""
        try:
            # Clean and prepare expression
            cleaned = expr_str.replace('\\', '').replace('{', '').replace('}', '')
            
            # Define symbols
            symbols = sp.symbols('x y z a b c')
            
            # Parse expression
            parsed = sp.sympify(cleaned)
            return parsed
        except:
            return sp.sympify("0")  # Return zero for invalid expressions
