import pytest
import torch
from torch.nn import functional as F


@pytest.mark.parametrize("shifted", [False, True])
def test_sol_windows_against_dense_mask(shifted):
    from ditjet.sol import window_attention, window_plan

    torch.manual_seed(71)
    shape = (7, 2, 18)
    pixels = 7 * 2 * 18
    total = pixels + 10
    ids = torch.arange(total)
    mask = torch.zeros(total, total, dtype=torch.bool)
    frames = ids[:pixels] // 36
    blocks = frames // 5
    t = (frames + 2 * shifted) // 5
    x = (ids[:pixels] % 18 + 8 * shifted) // 16
    mask[:pixels, :pixels] = (t[:, None] == t) & (x[:, None] == x)
    for i in range(2):
        group = slice(pixels + i * 5, pixels + i * 5 + 5)
        mask[group, group] = True
        mask[group, :pixels] = blocks == i
        mask[:pixels, group] = torch.isin(t, t[blocks == i])[:, None]
    q, k, v = torch.randn(3, total, 2, 8)
    expected = F.scaled_dot_product_attention(
        q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), attn_mask=mask
    )
    plan = window_plan(shape, shifted, "cpu")
    sequence = torch.cat([rows.flatten() for rows, _ in plan])
    assert torch.equal(sequence.sort().values, ids)
    torch.testing.assert_close(
        window_attention(q, k, v, plan), expected.transpose(0, 1), rtol=1e-5, atol=1e-6
    )


def test_sol_unpatch_drop():
    from ditjet.sol import unpatch

    patches = torch.arange(148).view(37, 1, 1, 1, 4, 1, 1).expand(37, 2, 3, 3, 4, 16, 16)
    frames = unpatch(patches.reshape(37, 2, 3, -1))
    assert frames.shape == (1, 3, 124, 32, 48)
    assert frames[0, 1, :, 3, 19].tolist() == [i for i in range(148) if i % 20 >= 3]
