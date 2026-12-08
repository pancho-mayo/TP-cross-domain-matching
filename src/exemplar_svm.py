from dataclasses import dataclass

import numpy as np
from sklearn.svm import LinearSVC


"""
que nos devuelve este proceso?
w es la dirección que maximiza el margen entre esa imagen y los negativos
"""


"""
Config del SVM.
Parametro C = 0.01
--> ecuacion que resuelve svm:
    min_w,b 1/2 || w ||2^2 + C sum_i=1^m(alpha_i * max(0,1 - y_i(w^T x_i + b)))

    minimizar |w| -> equivale max el ancho del margen(tamano del margen). 
    el segundo temrino es hinge loss -> 0 si esta bien ubicado un dato(y fuera del margen) y crece linealmente
    si cae en el margen o del lado incorrecto

    aumentar el C implica entonce darle mas importancia a que ajuste mejor los datos o permitir que un mayor margen
    que algunos datos no queden del bien ajustados(permite no memorizar tanto los datos)
    REPASAR.

rondas de minado -> el paper recomienda 10. Fijarse cuanto aumenta esto al tiempo.

hard_per_round ???

random_state -> semilla para los num aleatorios
"""
@dataclass(frozen=True)
class ExemplarSVMConfig:
    c: float = 0.01
    max_iter: int = 2000
    n_initial_negatives: int = 2000
    n_mining_rounds: int = 10
    hard_per_round: int = 400
    random_state: int = 42


@dataclass
class TrainedExemplarSVM:
    model: LinearSVC
    weights: np.ndarray
    bias: float
    active_neg_indices: np.ndarray

    def predict_scores(self, features: np.ndarray) -> np.ndarray:
        """Devuelve el puntaje lineal (w^T x + b) para una matriz (M, D)."""
        feats = np.asarray(features, dtype=np.float32)
        if feats.ndim == 1:
            feats = feats[None, :]
        scores = feats @ self.weights + self.bias
        return scores.astype(np.float32)


def _fit_linear_svm(
    pos_feature: np.ndarray,
    neg_features: np.ndarray,
    config: ExemplarSVMConfig,
) -> LinearSVC:
    x_pos = np.asarray(pos_feature, dtype=np.float32).reshape(1, -1)
    x_neg = np.asarray(neg_features, dtype=np.float32)
    if x_neg.ndim != 2 or x_neg.shape[1] != x_pos.shape[1]:
        raise ValueError(
            f"Dimensiones incompatibles entre positivo {x_pos.shape} y negativos {x_neg.shape}."
        )

    x_train = np.vstack([x_pos, x_neg])
    y_train = np.concatenate(
        [
            np.ones(1, dtype=np.int32),
            -np.ones(x_neg.shape[0], dtype=np.int32),
        ]
    )

    clf = LinearSVC(
        C=config.c,
        class_weight="balanced",
        max_iter=config.max_iter,
        random_state=config.random_state,
    )
    clf.fit(x_train, y_train)
    return clf


def train_exemplar_svm(
    pos_feature: np.ndarray,
    neg_pool: np.ndarray,
    config: ExemplarSVMConfig = ExemplarSVMConfig(),
) -> TrainedExemplarSVM:
    """
    Entrena un Exemplar-SVM para un descriptor positivo (1D, forma (D,))
    usando un pool de negativos (2D, forma (N_neg, D)) y rondas iterativas
    de hard negative mining.
    """
    pos_vec = np.asarray(pos_feature, dtype=np.float32).ravel()
    neg_all = np.asarray(neg_pool, dtype=np.float32)

    if neg_all.ndim != 2 or neg_all.shape[0] == 0:
        raise ValueError("neg_pool debe ser una matriz 2D no vacía.")
    if neg_all.shape[1] != pos_vec.shape[0]:
        raise ValueError(
            f"La dimensión de pos_feature ({pos_vec.shape[0]}) no coincide con neg_pool ({neg_all.shape[1]})."
        )

    rng = np.random.default_rng(config.random_state)
    n_total_neg = neg_all.shape[0]
    n_init = min(config.n_initial_negatives, n_total_neg)

    active_indices = rng.choice(n_total_neg, size=n_init, replace=False)
    active_set = set(int(i) for i in active_indices)

    clf = _fit_linear_svm(pos_vec, neg_all[active_indices], config)

    for _ in range(config.n_mining_rounds):
        available_indices = np.array(
            [i for i in range(n_total_neg) if i not in active_set],
            dtype=np.int64,
        )
        if available_indices.size == 0 or config.hard_per_round <= 0:
            break

        neg_scores = clf.decision_function(neg_all[available_indices])

        # Priorizamos negativos con score > -1.0 (violan o rozan el margen);
        # si hay menos que hard_per_round, completamos con los de mayor score.
        violators_mask = neg_scores > -1.0
        violator_candidates = available_indices[violators_mask]

        if violator_candidates.size > 0:
            violator_scores = neg_scores[violators_mask]
            order = np.argsort(-violator_scores)
            selected = violator_candidates[order[: config.hard_per_round]]
        else:
            order = np.argsort(-neg_scores)
            selected = available_indices[order[: config.hard_per_round]]

        for idx in selected:
            active_set.add(int(idx))

        active_indices = np.array(sorted(active_set), dtype=np.int64)
        clf = _fit_linear_svm(pos_vec, neg_all[active_indices], config)

    weights = clf.coef_.ravel().astype(np.float32)
    bias = float(clf.intercept_[0])

    return TrainedExemplarSVM(
        model=clf,
        weights=weights,
        bias=bias,
        active_neg_indices=active_indices,
    )


def rank_gallery(
    model: TrainedExemplarSVM,
    gallery_features: np.ndarray,
    gallery_paths: list[str] | None = None,
    top_k: int | None = None,
) -> list[dict]:
    """
    Puntúa las imágenes de la galería y devuelve una lista ordenada
    de mayor a menor puntaje.
    """
    scores = model.predict_scores(gallery_features)
    ranked_indices = np.argsort(-scores)

    if top_k is not None:
        ranked_indices = ranked_indices[:top_k]

    results: list[dict] = []
    for rank_pos, idx in enumerate(ranked_indices, start=1):
        i = int(idx)
        entry = {
            "rank": rank_pos,
            "index": i,
            "score": float(scores[i]),
        }
        if gallery_paths is not None:
            entry["path"] = gallery_paths[i]
        results.append(entry)

    return results