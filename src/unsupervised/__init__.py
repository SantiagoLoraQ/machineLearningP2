"""Módulo de Aprendizaje No Supervisado (Segunda Entrega).

Implementa la extracción de 74 descriptores bioacústicos sin etiquetas,
reducción dimensional (PCA y t-SNE) y agrupamiento no supervisado
(K-Means, Agrupamiento Jerárquico Ward y HDBSCAN).
"""

UNSUPERVISED_STATUS: dict = {
    "status": "ready",
    "implemented": True,
    "delivery": "Segunda Entrega",
    "title": "Aprendizaje No Supervisado: Descubrimiento de Perfiles Bioacústicos",
    "description": (
        "Módulo implementado para la Segunda Entrega: extrae 74 descriptores "
        "espectrales, cepstrales y rítmicos sin utilizar etiquetas, aplica PCA y "
        "t-SNE, y compara K-Means, Agrupamiento Jerárquico (Ward) y HDBSCAN "
        "para descubrir gremios acústicos en la avifauna de Bolivia."
    ),
    "module_directory": "src/unsupervised/",
    "implemented_components": [
        "Extracción de 74 descriptores acústicos sin etiquetas (src/unsupervised/features.py)",
        "Reducción dimensional PCA (>=85% varianza) y proyección 2D t-SNE",
        "Barrido de K (Método del Codo y Silhouette Score) y comparación K-Means / Ward / HDBSCAN",
        "Mapa 2D interactivo, perfiles bioacústicos y asignación en vivo desde React/FastAPI",
    ],
}
