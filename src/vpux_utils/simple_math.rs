//! core/simple_math.{hpp,cpp} — the work-size expression evaluator
//! (simple_math.hpp:19-113, simple_math.cpp:16-295).
//!
//! Grammar: +,-,*,/,% and (,); functions floor/ceil/round/abs/sqrt;
//! single-char-or-identifier variables; IntOrFloat keeps int-ness when
//! both operands are ints.

use crate::vpux_utils::error::VpuxException;
use std::collections::BTreeMap;
use std::collections::HashMap;

/// simple_math.hpp:44-70 — IntOrFloat.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum IntOrFloat {
    Int(i32),
    Float(f32),
}

impl IntOrFloat {
    pub fn is_int(&self) -> bool {
        matches!(self, IntOrFloat::Int(_))
    }
    pub fn as_int(&self) -> i32 {
        match self {
            IntOrFloat::Int(i) => *i,
            IntOrFloat::Float(f) => *f as i32,
        }
    }
    pub fn as_float(&self) -> f32 {
        match self {
            IntOrFloat::Int(i) => *i as f32,
            IntOrFloat::Float(f) => *f,
        }
    }

    /// simple_math.cpp:50-66 — string ctor: int first, then float, else throw.
    pub fn from_str(s: &str) -> Result<IntOrFloat, VpuxException> {
        if let Ok(i) = s.parse::<i32>() {
            return Ok(IntOrFloat::Int(i));
        }
        if let Ok(mut f) = s.parse::<f64>() {
            // getAsDouble accepts trailing characters (strtof semantics at
            // the number-parse call sites); parse::<f64> is the strict subset
            // used by the compiler's own variable formats
            f = f;
            return Ok(IntOrFloat::Float(f as f32));
        }
        crate::vpux_throw!("Failed to convert string '{0}' to number", s);
    }
}

/// simple_math.cpp:68-80 — applyOp: int op int stays int.
fn apply_op(a: IntOrFloat, b: IntOrFloat, op: char) -> IntOrFloat {
    if a.is_int() && b.is_int() {
        let (x, y) = (a.as_int(), b.as_int());
        return IntOrFloat::Int(match op {
            '+' => x + y,
            '-' => x - y,
            '*' => x.wrapping_mul(y),
            '/' => x / y,
            '%' => x % y,
            _ => unreachable!(),
        });
    }
    let (x, y) = (a.as_float(), b.as_float());
    IntOrFloat::Float(match op {
        '+' => x + y,
        '-' => x - y,
        '*' => x * y,
        '/' => x / y,
        '%' => x % y,
        _ => unreachable!(),
    })
}

fn apply_unary(x: IntOrFloat, f: &str) -> IntOrFloat {
    // simple_math.cpp:103-122
    let v = x.as_float();
    IntOrFloat::Float(match f {
        "floor" => v.floor(),
        "ceil" => v.ceil(),
        "round" => v.round(),
        "abs" => v.abs(),
        "sqrt" => v.sqrt(),
        _ => unreachable!(),
    })
}

fn is_function(token: &str) -> bool {
    matches!(token, "floor" | "ceil" | "round" | "abs" | "sqrt")
}

fn is_operator(token: char) -> bool {
    matches!(token, '+' | '-' | '*' | '/' | '%')
}

fn op_priority(token: char) -> i32 {
    // simple_math.cpp:94-99
    match token {
        '+' | '-' => 0,
        '*' | '/' | '%' => 1,
        _ => unreachable!(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum TokenType {
    Value,
    Operator,
    Function,
}

#[derive(Debug, Clone)]
struct Token {
    token_type: TokenType,
    value: IntOrFloat,
    op_name: String,
}

/// simple_math.hpp:73-113 — MathExpression.
#[derive(Debug, Default)]
pub struct MathExpression {
    vars: HashMap<String, IntOrFloat>,
    tokens: Vec<Token>,
}

impl MathExpression {
    pub fn new() -> Self {
        Self::default()
    }

    /// simple_math.cpp:91-100 — setVariables (drops non-numeric values).
    pub fn set_variables(&mut self, variables: &BTreeMap<String, String>) {
        for (name, value) in variables {
            if let Ok(v) = IntOrFloat::from_str(value) {
                self.vars.insert(name.clone(), v);
            }
        }
    }

    /// simple_math.cpp:151-246 — parse (shunting-yard into _tokens).
    pub fn parse(&mut self, expression: &str) -> Result<(), VpuxException> {
        self.tokens.clear();
        let mut token_stack: Vec<String> = Vec::new();

        let chars: Vec<char> = expression.chars().collect();
        let mut pos = 0usize;
        while pos < chars.len() {
            let cur_ch = chars[pos];
            if cur_ch == ' ' || cur_ch == '\t' {
                pos += 1;
                continue;
            }

            // parse number (simple_math.cpp:135-147)
            if cur_ch.is_ascii_digit() {
                let mut len = 0usize;
                while pos + len < chars.len()
                    && (chars[pos + len].is_ascii_digit() || chars[pos + len] == '.')
                {
                    len += 1;
                }
                let cur_token: String = chars[pos..pos + len].iter().collect();
                self.tokens.push(Token {
                    token_type: TokenType::Value,
                    value: IntOrFloat::from_str(&cur_token)?,
                    op_name: String::new(),
                });
                pos += len;
                continue;
            }

            // parse variable/function (simple_math.cpp:149-165)
            if cur_ch.is_ascii_alphabetic() {
                let mut len = 0usize;
                while pos + len < chars.len()
                    && (chars[pos + len].is_ascii_alphanumeric() || chars[pos + len] == '_')
                {
                    len += 1;
                }
                let cur_token: String = chars[pos..pos + len].iter().collect();
                pos += len;
                if is_function(&cur_token) {
                    token_stack.push(cur_token);
                    continue;
                }
                if let Some(v) = self.vars.get(&cur_token) {
                    self.tokens.push(Token {
                        token_type: TokenType::Value,
                        value: *v,
                        op_name: String::new(),
                    });
                    continue;
                }
            }

            // parse operator (simple_math.cpp:167-186)
            if is_operator(cur_ch) {
                while let Some(top) = token_stack.last() {
                    let top_is_fn = is_function(top);
                    let top_is_op = top.chars().next().map(is_operator).unwrap_or(false);
                    if top_is_fn
                        || (top_is_op
                            && op_priority(top.chars().next().unwrap()) >= op_priority(cur_ch))
                    {
                        let top = token_stack.pop().unwrap();
                        let token_type = if is_function(&top) {
                            TokenType::Function
                        } else {
                            TokenType::Operator
                        };
                        self.tokens.push(Token {
                            token_type,
                            value: IntOrFloat::Int(0),
                            op_name: top,
                        });
                    } else {
                        break;
                    }
                }
                token_stack.push(cur_ch.to_string());
                pos += 1;
                continue;
            }

            if cur_ch == '(' {
                token_stack.push("(".to_string());
                pos += 1;
                continue;
            }

            if cur_ch == ')' {
                while let Some(top) = token_stack.last() {
                    if top == "(" {
                        break;
                    }
                    let top = token_stack.pop().unwrap();
                    let token_type = if is_function(&top) {
                        TokenType::Function
                    } else {
                        TokenType::Operator
                    };
                    self.tokens.push(Token {
                        token_type,
                        value: IntOrFloat::Int(0),
                        op_name: top,
                    });
                }
                crate::vpux_throw_when!(
                    token_stack.is_empty(),
                    "Mismatched parentheses in '{0}'",
                    expression
                );
                token_stack.pop();
                pos += 1;
                continue;
            }

            crate::vpux_throw!("Unknown token '{0}' in '{1}'", cur_ch, expression);
        }

        while let Some(top) = token_stack.pop() {
            crate::vpux_throw_when!(top == "(", "Mismatched parentheses in '{0}'", expression);
            let token_type = if is_function(&top) {
                TokenType::Function
            } else {
                TokenType::Operator
            };
            self.tokens.push(Token {
                token_type,
                value: IntOrFloat::Int(0),
                op_name: top,
            });
        }
        Ok(())
    }

    /// simple_math.cpp:248-295 — evaluate (RPN machine).
    pub fn evaluate(&self) -> Result<IntOrFloat, VpuxException> {
        let mut values: Vec<IntOrFloat> = Vec::new();
        for token in &self.tokens {
            match token.token_type {
                TokenType::Value => values.push(token.value),
                TokenType::Operator => {
                    crate::vpux_throw_unless!(
                        values.len() >= 2,
                        "Illegal expression: not enough values for operator evaluation"
                    );
                    let val2 = values.pop().unwrap();
                    let val1 = values.pop().unwrap();
                    let op = token.op_name.chars().next().unwrap();
                    values.push(apply_op(val1, val2, op));
                }
                TokenType::Function => {
                    crate::vpux_throw_when!(
                        values.is_empty(),
                        "Illegal expression: not enough values for function evaluation"
                    );
                    let val1 = values.pop().unwrap();
                    values.push(apply_unary(val1, &token.op_name));
                }
            }
        }
        crate::vpux_throw_unless!(
            values.len() == 1,
            "Illegal expression: not enough operators"
        );
        Ok(values[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval(expr: &str) -> IntOrFloat {
        let mut m = MathExpression::new();
        m.parse(expr).unwrap();
        m.evaluate().unwrap()
    }

    fn eval_vars(expr: &str, vars: &[(&str, &str)]) -> IntOrFloat {
        let mut m = MathExpression::new();
        let vm: BTreeMap<String, String> = vars
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        m.set_variables(&vm);
        m.parse(expr).unwrap();
        m.evaluate().unwrap()
    }

    #[test]
    fn int_arithmetic_stays_int() {
        assert_eq!(eval("2+3*4"), IntOrFloat::Int(14));
        assert_eq!(eval("(2+3)*4"), IntOrFloat::Int(20));
        assert_eq!(eval("10%3"), IntOrFloat::Int(1));
        assert_eq!(eval("7/2"), IntOrFloat::Int(3));
    }

    #[test]
    fn float_arithmetic() {
        assert_eq!(eval("2.5*2"), IntOrFloat::Float(5.0));
        match eval("1.5+1") {
            IntOrFloat::Float(f) => assert_eq!(f, 2.5),
            _ => panic!("expected float"),
        }
    }

    #[test]
    fn functions_and_vars() {
        assert_eq!(eval("floor(2.7)"), IntOrFloat::Float(2.0));
        assert_eq!(eval("ceil(2.1)"), IntOrFloat::Float(3.0));
        assert_eq!(eval("sqrt(16)"), IntOrFloat::Float(4.0));
        assert_eq!(
            eval_vars("W*C", &[("W", "16"), ("C", "3")]),
            IntOrFloat::Int(48)
        );
        assert_eq!(eval_vars("W/2", &[("W", "15")]), IntOrFloat::Int(7));
    }

    #[test]
    fn precedence_and_errors() {
        assert_eq!(eval("2+3*2"), IntOrFloat::Int(8));
        let mut m = MathExpression::new();
        assert!(m.parse("(1+2").is_err());
        let mut m = MathExpression::new();
        assert!(m.parse("1+@").is_err());
        let mut m = MathExpression::new();
        m.parse("1 2").unwrap();
        assert!(m.evaluate().is_err()); // not enough operators
    }

    #[test]
    fn unknown_var_is_a_parse_error() {
        // an unknown identifier falls through to the operator check and
        // hits VPUX_THROW("Unknown token") (simple_math.cpp:242-244)
        let mut m = MathExpression::new();
        assert!(m.parse("1+q").is_err());
    }
}
