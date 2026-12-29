; benchmark generated from python API
(set-info :status unknown)
(declare-fun N () Int)
(declare-fun exposure () Real)
(assert
 (>= N 0))
(assert
 (<= N 2147483647))
(assert
 (< 0 N))
(assert
 (>= 33554432 N))
(assert
 (<= (/ 4999999888241291.0 500000000000000000.0) exposure))
(assert
 (>= 16.0 exposure))
(assert
 (let ((?x23 (div (+ N 255) 256)))
(<= ?x23 0)))
(check-sat)

(check-sat)
