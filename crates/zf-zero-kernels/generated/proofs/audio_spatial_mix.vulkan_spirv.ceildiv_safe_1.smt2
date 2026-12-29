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
 (or (< FRAMES 0) (> (+ FRAMES 255) 9223372036854775807)))
(check-sat)

(check-sat)
