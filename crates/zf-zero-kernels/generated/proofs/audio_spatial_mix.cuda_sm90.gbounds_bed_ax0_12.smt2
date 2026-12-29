; benchmark generated from python API
(set-info :status unknown)
(declare-fun FRAMES () Int)
(declare-fun master_gain () Real)
(declare-fun surround_gain () Real)
(declare-fun blockIdx_0 () Int)
(declare-fun threadIdx_0 () Int)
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
 (>= blockIdx_0 0))
(assert
 (let ((?x27 (div (+ FRAMES 255) 256)))
 (< blockIdx_0 ?x27)))
(assert
 (>= threadIdx_0 0))
(assert
 (< threadIdx_0 256))
(assert
 (let ((?x111 (+ (* blockIdx_0 256) threadIdx_0)))
 (< ?x111 FRAMES)))
(assert
 (or (< (+ (* blockIdx_0 256) threadIdx_0) 0) (>= (+ (+ (* blockIdx_0 256) threadIdx_0) 0) FRAMES)))
(check-sat)

(check-sat)
