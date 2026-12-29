; benchmark generated from python API
(set-info :status unknown)
(declare-fun H () Int)
(declare-fun W () Int)
(declare-fun alpha () Real)
(assert
 (>= H 0))
(assert
 (<= H 2147483647))
(assert
 (>= W 0))
(assert
 (<= W 2147483647))
(assert
 (<= 3 H))
(assert
 (<= 3 W))
(assert
 (>= 8192 H))
(assert
 (>= 8192 W))
(assert
 (<= 0.0 alpha))
(assert
 (>= (/ 9800000190734863.0 10000000000000000.0) alpha))
(assert
 (or (< W 0) (> (+ W 15) 9223372036854775807)))
(check-sat)

(check-sat)
