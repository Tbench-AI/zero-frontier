; benchmark generated from python API
(set-info :status unknown)
(declare-fun TH () Int)
(declare-fun TW () Int)
(declare-fun H () Int)
(declare-fun W () Int)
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
 (let ((?x48 (div (+ H 15) 16)))
(<= ?x48 0)))
(check-sat)

(check-sat)
