from taxi_driver.env import LocalTaxiEnv, decode_state, encode_state


def test_encode_decode_roundtrip():
    state = encode_state(4, 3, 4, 2)

    assert decode_state(state) == (4, 3, 4, 2)


def test_successful_dropoff_finishes_episode():
    env = LocalTaxiEnv(max_steps=20, seed=1)
    env.s = encode_state(0, 4, 4, 1)

    state, reward, terminated, truncated, info = env.step(5)

    assert decode_state(state) == (0, 4, 1, 1)
    assert reward == 20
    assert terminated is True
    assert truncated is False
    assert info["success"] is True


def test_illegal_pickup_is_penalized():
    env = LocalTaxiEnv(max_steps=20, seed=1)
    env.s = encode_state(2, 2, 0, 1)

    _, reward, terminated, _, info = env.step(4)

    assert reward == -10
    assert terminated is False
    assert info["illegal_action"] is True
