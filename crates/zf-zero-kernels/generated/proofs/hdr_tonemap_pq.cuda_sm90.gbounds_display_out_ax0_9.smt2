; benchmark generated from python API
(set-info :status unknown)
(declare-fun N () Int)
(declare-fun exposure () Real)
(declare-fun blockIdx_0 () Int)
(declare-fun threadIdx_0 () Int)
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
 (>= blockIdx_0 0))
(assert
 (let ((?x23 (div (+ N 255) 256)))
 (< blockIdx_0 ?x23)))
(assert
 (>= threadIdx_0 0))
(assert
 (< threadIdx_0 256))
(assert
 (let ((?x114 (+ (* blockIdx_0 256) threadIdx_0)))
 (< ?x114 N)))
(assert
 (or (< (+ (* blockIdx_0 256) threadIdx_0) 0) (>= (+ (+ (* blockIdx_0 256) threadIdx_0) 0) N)))
(check-sat)

(check-sat)
