; benchmark generated from python API
(set-info :status unknown)
(declare-fun FRAMES () Int)
(declare-fun master_gain () Real)
(declare-fun surround_gain () Real)
(assert
 (>= FRAMES 0))
(assert
 (<= FRAMES 2147483647))
(assert
 (< 0 FRAMES))
(assert
 (>= 16777216 FRAMES))
(assert
 (<= 0.0 master_gain))
(assert
 (>= 4.0 master_gain))
(assert
 (<= 0.0 surround_gain))
(assert
 (>= 2.0 surround_gain))
(assert
 (let ((?x27 (div (+ FRAMES 255) 256)))
(<= ?x27 0)))
(check-sat)

(check-sat)
