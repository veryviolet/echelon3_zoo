"""Фичеризация атомов комплекса для докинга — отдельный сменный класс."""
import numpy as np

_ELEMENTS = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "H"]
ATOM_FEATURE_DIM = len(_ELEMENTS) + 1 + 1        # one-hot элемента (+«прочее») + флаг «лиганд»


def element_onehot(sym):
    v = [1.0 if sym == e else 0.0 for e in _ELEMENTS]
    v.append(1.0 if sym not in _ELEMENTS else 0.0)
    return v


class ComplexFeaturizer:
    """Атомные признаки: one-hot химического элемента (+«прочее») + флаг лиганд/белок.
    Заменяется своим классом (напр. с зарядами/гибридизацией) без правки датасета."""

    feature_dim = ATOM_FEATURE_DIM

    def atom(self, sym, is_ligand):
        return element_onehot(sym) + [1.0 if is_ligand else 0.0]

    def build(self, ligand_syms, pocket_syms):
        rows = ([self.atom(s, True) for s in ligand_syms]
                + [self.atom(s, False) for s in pocket_syms])
        return np.array(rows, dtype=np.float32)
