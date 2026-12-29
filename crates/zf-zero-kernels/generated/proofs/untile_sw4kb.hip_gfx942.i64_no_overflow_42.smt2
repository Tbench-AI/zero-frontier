; benchmark generated from python API
(set-info :status unknown)
(declare-fun TH () Int)
(declare-fun TW () Int)
(declare-fun H () Int)
(declare-fun W () Int)
(declare-fun blockIdx_0 () Int)
(declare-fun blockIdx_1 () Int)
(declare-fun threadIdx_0 () Int)
(declare-fun threadIdx_1 () Int)
(assert
 (>= TH 0))
(assert
 (<= TH 2147483647))
(assert
 (>= TW 0))
(assert
 (<= TW 2147483647))
(assert
 (>= H 0))
(assert
 (<= H 2147483647))
(assert
 (>= W 0))
(assert
 (<= W 2147483647))
(assert
 (< 0 TH))
(assert
 (< 0 TW))
(assert
 (>= 1024 TH))
(assert
 (>= 1024 TW))
(assert
 (= H (* TH 8)))
(assert
 (= W (* TW 8)))
(assert
 (>= blockIdx_0 0))
(assert
 (< blockIdx_0 (div (+ W 15) 16)))
(assert
 (>= blockIdx_1 0))
(assert
 (let ((?x48 (div (+ H 15) 16)))
 (< blockIdx_1 ?x48)))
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
 (let ((?x445 (* 32 (div (mod (+ (* blockIdx_1 16) threadIdx_1) 8) 4))))
(let ((?x395 (* 16 (div (mod (+ (* blockIdx_0 16) threadIdx_0) 8) 4))))
(let ((?x392 (mod (div (mod (+ (* blockIdx_1 16) threadIdx_1) 8) 2) 2)))
(let ((?x315 (mod (div (mod (+ (* blockIdx_0 16) threadIdx_0) 8) 2) 2)))
(let ((?x451 (* 2 (mod (mod (+ (* blockIdx_1 16) threadIdx_1) 8) 2))))
(let ((?x353 (+ (mod (mod (+ (* blockIdx_0 16) threadIdx_0) 8) 2) ?x451)))
(let ((?x211 (+ (+ (+ (+ ?x353 (* 4 ?x315)) (* 8 ?x392)) ?x395) ?x445)))
(or (< ?x211 (- 9223372036854775808)) (> ?x211 9223372036854775807))))))))))
(check-sat)

(check-sat)
