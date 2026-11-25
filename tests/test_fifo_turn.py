"""FIFOTurn with a capacity above 1: parallel requests, and the barrier that
drains every running request before a model/backend switch."""
import threading
import time

from llama_proxy import FIFOTurn


def _acquire(turn, tag, barrier=False, log=None):
    log = log if log is not None else []
    pos = turn.acquire(f"req-{tag}", barrier=barrier)
    log.append(("start", tag, pos))
    return pos


def test_two_run_at_once_third_waits():
    turn = FIFOTurn(2)
    log = []
    threads = [threading.Thread(target=_acquire, args=(turn, i, False, log)) for i in range(3)]
    for t in threads:
        t.start()
    time.sleep(0.3)
    started = [e for e in log if e[0] == "start"]
    assert len(started) == 2, started          # the third waits for a free permit
    assert turn.queued() == 1
    assert turn.in_flight() == 2

    turn.release()
    time.sleep(0.3)
    started = [e for e in log if e[0] == "start"]
    assert len(started) == 3, started          # the waiter got the released permit
    assert turn.queued() == 0
    for _ in range(2):
        turn.release()
    assert turn.in_flight() == 0


def test_barrier_waits_for_all_running_requests():
    turn = FIFOTurn(3)
    log = []
    for i in range(3):
        threading.Thread(target=_acquire, args=(turn, f"r{i}", False, log)).start()
    time.sleep(0.3)
    assert turn.in_flight() == 3

    switcher = threading.Thread(target=_acquire, args=(turn, "switch", True, log))
    switcher.start()
    time.sleep(0.3)
    # the switch request has not started: it drains the three running ones first
    assert not any(e[1] == "switch" for e in log), log
    assert turn.queued() == 1

    for _ in range(3):
        turn.release()
    switcher.join(timeout=2)
    assert any(e[1] == "switch" for e in log), log   # it runs once everything drained
    assert turn.active() and turn.in_flight() == 0   # the barrier holds every permit
    turn.release()                                   # the switch request is done (it held all 3)
    assert turn.in_flight() == 0


def test_barrier_blocks_new_arrivals_while_draining():
    turn = FIFOTurn(2)
    log = []
    _acquire(turn, "a", False, log)
    _acquire(turn, "b", False, log)
    threading.Thread(target=_acquire, args=(turn, "switch", True, log)).start()
    time.sleep(0.3)
    turn.release()                              # "a" finishes
    time.sleep(0.3)
    assert not any(e[1] == "switch" for e in log), log   # still draining "b"
    threading.Thread(target=_acquire, args=(turn, "late", False, log)).start()
    time.sleep(0.3)
    assert not any(e[1] == "late" for e in log), log     # new arrivals queue behind the switch
    turn.release()                              # "b" finishes -> the switch runs
    time.sleep(0.3)
    assert any(e[1] == "switch" for e in log), log
    assert turn.active() and turn.in_flight() == 0
    turn.release()                              # the switch is done -> "late" may run
    time.sleep(0.3)
    assert any(e[1] == "late" for e in log), log
    turn.release()                              # "late" finishes
    assert turn.in_flight() == 0 and turn.queued() == 0


def test_downgrade_after_the_switch_lets_others_run():
    turn = FIFOTurn(2)
    log = []
    _acquire(turn, "a", False, log)
    threading.Thread(target=_acquire, args=(turn, "switch", True, log)).start()
    time.sleep(0.3)
    turn.release()                              # "a" finishes -> the switch drains and runs
    time.sleep(0.3)
    assert any(e[1] == "switch" for e in log), log
    turn.downgrade()                            # the switch itself is over: keep one permit
    threading.Thread(target=_acquire, args=(turn, "beside", False, log)).start()
    time.sleep(0.3)
    assert any(e[1] == "beside" for e in log), log   # it runs beside the switched request
    assert turn.in_flight() == 2
    turn.release()                              # the switch request's generation finishes
    turn.release()                              # "beside" finishes
    assert turn.in_flight() == 0 and turn.queued() == 0


def test_capacity_one_behaves_as_before():
    turn = FIFOTurn(1)
    log = []
    _acquire(turn, "a", False, log)
    threading.Thread(target=_acquire, args=(turn, "b", False, log)).start()
    time.sleep(0.3)
    assert len([e for e in log if e[0] == "start"]) == 1
    assert turn.queued() == 1
    turn.release()
    time.sleep(0.3)
    assert len([e for e in log if e[0] == "start"]) == 2
    turn.release()
