; benchmark generated from python API
(set-info :status unknown)
(declare-fun H () Int)
(declare-fun W () Int)
(declare-fun alpha () Real)
(declare-fun blockIdx_0 () Int)
(declare-fun blockIdx_1 () Int)
(declare-fun threadIdx_0 () Int)
(declare-fun threadIdx_1 () Int)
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
 (>= blockIdx_0 0))
(assert
 (< blockIdx_0 (div (+ W 15) 16)))
(assert
 (>= blockIdx_1 0))
(assert
 (let ((?x35 (div (+ H 15) 16)))
 (< blockIdx_1 ?x35)))
(assert
 (>= threadIdx_0 0))
(assert
 (< threadIdx_0 16))
(assert
 (>= threadIdx_1 0))
(assert
 (< threadIdx_1 16))
(assert
 (and (< (+ (* blockIdx_0 16) threadIdx_0) W) (< (+ (* blockIdx_1 16) threadIdx_1) H)))
(assert
 (let (($x449 (and (< 0 (+ (* blockIdx_0 16) threadIdx_0)) (< 0 (+ (* blockIdx_1 16) threadIdx_1)))))
 (and (and $x449 (< (+ (+ (* blockIdx_0 16) threadIdx_0) 1) W)) (< (+ (+ (* blockIdx_1 16) threadIdx_1) 1) H))))
(assert
 (or (< (- (+ (* blockIdx_1 16) threadIdx_1) 1) (- 9223372036854775808)) (> (- (+ (* blockIdx_1 16) threadIdx_1) 1) 9223372036854775807)))
(check-sat)

(check-sat)
