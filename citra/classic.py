"""Praproses, ekstraksi HOG dan klasifikasi SVM tanpa model deep learning."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC

from .data import MODEL_ROOT, pixel_box, read_image

HOG = cv2.HOGDescriptor((48, 64), (16, 16), (8, 8), (8, 8), 9)
CARD_SIZE = (160, 224)
NO_PREDICTION = "Gagal"


@dataclass
class ClassicResult:
    label: str | None
    title: str
    preview: np.ndarray
    box: tuple[int, int, int, int] | None = None


def scale_to(image, maximum):
    factor = min(1.0, maximum / max(image.shape[:2]))
    if factor == 1.0:
        return image
    return cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)


def hog(image):
    normalized = cv2.resize(image, (48, 64), interpolation=cv2.INTER_AREA)
    return HOG.compute(normalized).ravel()


def iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    area = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    return area / max(1, (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - area)


def sliding_boxes(shape):
    height, width = shape[:2]
    for fraction in (0.23, 0.33, 0.46, 0.63, 0.83):
        for aspect in (0.67, 1.05, 1.55, 2.30, 3.1):
            side = min(height, width) * fraction
            w = min(width, round(side * aspect ** .5))
            h = min(height, round(side / aspect ** .5))
            if min(w, h) < 12:
                continue
            xs = list(range(0, width - w + 1, max(1, w // 2)))
            ys = list(range(0, height - h + 1, max(1, h // 2)))
            for y in sorted(set(ys + [height - h])):
                for x in sorted(set(xs + [width - w])):
                    yield x, y, x + w, y + h


def gesture_inputs(image):
    return cv2.cvtColor(scale_to(image, 360), cv2.COLOR_BGR2GRAY)


def crop(image, box):
    x1, y1, x2, y2 = box
    return image[y1:y2, x1:x2]


def gesture_scores(image, model):
    gray = gesture_inputs(image)
    boxes = list(sliding_boxes(gray.shape))
    if not boxes:
        boxes = [(0, 0, gray.shape[1], gray.shape[0])]
    features = np.asarray([hog(crop(gray, box)) for box in boxes])
    indices = np.argsort(model["locator"].decision_function(features))[-8:]
    scores = model["regional"].decision_function(features[indices])
    best = indices[np.argmax(scores.max(axis=1))]
    regional = np.median(scores, axis=0)
    context = model["context"].decision_function([hog(gray)])[0]
    box = boxes[best]
    return regional, context, crop(gray, box), box, gray.shape


def jitter_box(box, shape, rng):
    x1, y1, x2, y2 = box
    height, width = shape
    dx, dy = (x2 - x1) * 0.17, (y2 - y1) * 0.17
    return (
        min(width - 1, max(0, round(x1 + rng.uniform(-dx, dx)))),
        min(height - 1, max(0, round(y1 + rng.uniform(-dy, dy)))),
        min(width, max(1, round(x2 + rng.uniform(-dx, dx)))),
        min(height, max(1, round(y2 + rng.uniform(-dy, dy)))),
    )


def train_gestures(dataset):
    from threadpoolctl import threadpool_limits

    rng = np.random.default_rng(4073)
    regional, regions_labels, context, context_labels, negative = [], [], [], [], []
    training_images = []
    for sample in dataset.split("train"):
        gray = gesture_inputs(read_image(sample.path))
        box = pixel_box(sample.box, gray)
        training_images.append((gray, box, sample.label))
        for candidate in (box, *(jitter_box(box, gray.shape, rng) for _ in range(3))):
            roi = crop(gray, candidate)
            if not roi.size:
                continue
            regional.extend((hog(roi), hog(cv2.flip(roi, 1))))
            regions_labels.extend([sample.label] * 2)
        context.extend((hog(gray), hog(cv2.flip(gray, 1))))
        context_labels.extend([sample.label] * 2)
        boxes = list(sliding_boxes(gray.shape))
        rng.shuffle(boxes)
        negative.extend(hog(crop(gray, candidate)) for candidate in
                        [candidate for candidate in boxes if iou(candidate, box) < 0.14][:16])

    baseline = {
        "kind": "gesture",
        "regional": LinearSVC(C=0.15, dual="auto").fit(regional, regions_labels),
        "context": LinearSVC(C=0.15, dual="auto").fit(context, context_labels),
        "locator": LinearSVC(C=0.1, dual="auto", class_weight="balanced").fit(
            regional + negative, [1] * len(regional) + [0] * len(negative)),
    }

    dense_positive, dense_labels, hard_negative = [], [], []
    with threadpool_limits(limits=2):
        for gray, actual, label in training_images:
            matches = sorted(((iou(box, actual), box) for box in sliding_boxes(gray.shape)), reverse=True)
            for overlap, box in matches[:4]:
                if overlap >= 0.40:
                    dense_positive.append(hog(crop(gray, box)))
                    dense_labels.append(label)
            features = np.asarray([hog(crop(gray, box)) for overlap, box in matches if overlap < 0.24])
            if len(features):
                ranks = baseline["locator"].decision_function(features)
                hard_negative.extend(features[np.argsort(ranks)[-10:]])
    all_positive = regional + dense_positive
    all_negative = negative + hard_negative
    refined = dict(
        baseline,
        regional=LinearSVC(C=0.15, dual="auto").fit(all_positive, regions_labels + dense_labels),
        locator=LinearSVC(C=0.1, dual="auto", class_weight="balanced").fit(
            all_positive + all_negative, [1] * len(all_positive) + [0] * len(all_negative)),
    )

    validation = [(scale_to(read_image(sample.path), 360), sample.label) for sample in dataset.split("valid")]
    expected = [label for _, label in validation]
    ranking = []
    models = {"baseline": baseline, "hard-negative": refined}
    with threadpool_limits(limits=2):
        for variant, model in models.items():
            scores = [gesture_scores(image, model)[:2] for image, _ in validation]
            classes = model["regional"].classes_
            for weight in (0, 0.25, 0.50, 0.75, 1):
                predicted = [classes[np.argmax((1 - weight) * region + weight * whole)]
                             for region, whole in scores]
                ranking.append(dict(variant=variant, weight=weight, accuracy=accuracy_score(expected, predicted),
                                    macro_f1=f1_score(expected, predicted, labels=dataset.names,
                                                      average="macro", zero_division=0)))
    best = max(ranking, key=lambda row: (row["accuracy"], row["macro_f1"]))
    model = models[best["variant"]]
    model.update(context_weight=best["weight"], variant=best["variant"], validation_accuracy=best["accuracy"],
                 validation_f1=best["macro_f1"], validation_candidates=ranking)
    return model


def order_corners(corners):
    points = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    points = points[np.argsort(angles)]
    points = np.roll(points, -int(np.argmin(points.sum(axis=1))), axis=0)
    width = np.linalg.norm(points[1] - points[0]) + np.linalg.norm(points[2] - points[3])
    height = np.linalg.norm(points[3] - points[0]) + np.linalg.norm(points[2] - points[1])
    if width > height:
        points = np.roll(points, -1, axis=0)
        width, height = height, width
    return points, width / max(height, 1)


def rectify(image, points, size):
    width, height = size
    destination = np.float32([(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)])
    transform = cv2.getPerspectiveTransform(points, destination)
    return cv2.warpPerspective(image, transform, size)


def find_card(image):
    resized = scale_to(image, 560)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    area = gray.size
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    masks = [cv2.Canny(gray, 35, 110)]
    masks += [cv2.inRange(gray, level, 255) for level in (100, 155, 200)]
    masks += [cv2.inRange(gray, level, 255) & cv2.inRange(saturation, 0, 72) for level in (55, 100, 155)]

    best = None
    best_score = -np.inf
    for mask in masks:
        joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours = cv2.findContours(joined, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:15]:
            contour_area = cv2.contourArea(contour)
            if not 0.017 * area <= contour_area <= 0.92 * area:
                continue
            hull = cv2.convexHull(contour)
            corners = cv2.approxPolyDP(hull, 0.025 * cv2.arcLength(hull, True), True)
            if len(corners) != 4:
                corners = cv2.boxPoints(cv2.minAreaRect(contour))
            points, aspect = order_corners(corners)
            rectangle = cv2.contourArea(points)
            if not 0.46 <= aspect <= 0.95 or rectangle <= 0:
                continue
            fill = min(1, contour_area / rectangle)
            if fill < 0.64:
                continue
            panel = rectify(hsv, points, (40, 56))[4:-4, 3:-3]
            achromatic = np.mean(panel[:, :, 1] < 80)
            paper = np.mean((panel[:, :, 1] < 80) & (panel[:, :, 2] > 100))
            edge = rectify(gray, points, (40, 56))
            edge_strength = np.mean(np.max(np.abs(np.diff(edge[:7, :].astype(float), axis=0)), axis=0))
            score = (
                1.55 * fill + 1.6 * achromatic + 1.3 * paper
                - 1.8 * abs(aspect - 0.71) + min(0.3, edge_strength / 120)
                + 0.23 * np.sqrt(rectangle / area)
            )
            if score > best_score:
                best_score, best = score, points
    if best is None or best_score < 3.0:
        return None, None, masks[0]
    height, width = image.shape[:2]
    points = best * np.float32([width / resized.shape[1], height / resized.shape[0]])
    return rectify(image, points, CARD_SIZE), points, masks[0]


def card_features(warped):
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    turns = (gray, cv2.rotate(gray, cv2.ROTATE_180))
    # Dua indeks kartu yang saling berseberangan memberi representasi invarian 180°.
    corners = np.mean([hog(turn[3:60, 3:41]) for turn in turns], axis=0)
    global_hog = np.mean([hog(turn[8:-8, 7:-7]) for turn in turns], axis=0)
    hsv = cv2.cvtColor(warped[6:-6, 6:-6], cv2.COLOR_BGR2HSV)
    red = ((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 165)) & (hsv[:, :, 1] > 90)
    return global_hog, corners, np.asarray([4 * np.sqrt(np.mean(red))], dtype=np.float32)


def card_vector(features, corner_weight):
    whole, corner, color = features
    return np.concatenate((whole, corner * corner_weight, color))


def train_cards(dataset):
    train_features, train_labels = [], []
    for sample in dataset.split("train"):
        warped, _, _ = find_card(read_image(sample.path))
        if warped is not None:
            train_features.append(card_features(warped))
            train_labels.append(sample.label)
    if set(train_labels) != set(dataset.names):
        raise ValueError("Segmentasi pelatihan tidak menghasilkan contoh untuk seluruh kelas.")

    valid_features, truth = [], []
    for sample in dataset.split("valid"):
        warped, _, _ = find_card(read_image(sample.path))
        valid_features.append(card_features(warped) if warped is not None else None)
        truth.append(sample.label)
    located = [index for index, feature in enumerate(valid_features) if feature is not None]
    best = None
    candidates = []
    for corner_weight in (0, 0.75, 1.5):
        train_vectors = [card_vector(feature, corner_weight) for feature in train_features]
        vectors = [card_vector(valid_features[index], corner_weight) for index in located]
        for c_value in (0.15, 1.0):
            classifier = LinearSVC(C=c_value, dual="auto").fit(train_vectors, train_labels)
            predicted = np.full(len(truth), NO_PREDICTION, dtype=object)
            if located:
                predicted[located] = classifier.predict(vectors)
            accuracy = accuracy_score(truth, predicted)
            f1 = f1_score(truth, predicted, labels=dataset.names, average="macro", zero_division=0)
            candidates.append(dict(corner_weight=corner_weight, c=c_value, accuracy=accuracy, macro_f1=f1))
            if best is None or (accuracy, f1) > (best["validation_accuracy"], best["validation_f1"]):
                best = dict(kind="card", classifier=classifier, corner_weight=corner_weight,
                            validation_accuracy=accuracy, validation_f1=f1, c=c_value,
                            training_localized=len(train_labels), validation_localized=len(located))
    return dict(best, validation_candidates=candidates)


def fit_classifier(dataset, model_root=MODEL_ROOT):
    cv2.setNumThreads(2)
    model = train_gestures(dataset) if dataset.task == "rock-paper-scissors" else train_cards(dataset)
    path = Path(model_root) / dataset.task / "classic.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)
    print(f"{dataset.task}: accuracy validasi {model['validation_accuracy']:.4f}, "
          f"macro F1 {model['validation_f1']:.4f}", flush=True)


class ClassicClassifier:
    def __init__(self, task, model_root=MODEL_ROOT):
        self.model = joblib.load(Path(model_root) / task / "classic.joblib")

    def predict(self, image):
        if self.model["kind"] == "gesture":
            region, context, preview, box, shape = gesture_scores(image, self.model)
            weight = self.model["context_weight"]
            index = np.argmax((1 - weight) * region + weight * context)
            label = str(self.model["regional"].classes_[index])
            height, width = image.shape[:2]
            sx, sy = width / shape[1], height / shape[0]
            x1, y1, x2, y2 = box
            return ClassicResult(label, "Area kandidat gestur", preview,
                                 (round(x1 * sx), round(y1 * sy), round(x2 * sx), round(y2 * sy)))

        warped, points, edges = find_card(image)
        if warped is None:
            return ClassicResult(None, "Tepi citra", edges)
        feature = card_vector(card_features(warped), self.model["corner_weight"])
        label = str(self.model["classifier"].predict([feature])[0])
        x, y, w, h = cv2.boundingRect(points)
        return ClassicResult(label, "Kartu setelah koreksi perspektif", warped, (x, y, x + w, y + h))


def draw_classic(image, result):
    canvas = image.copy()
    if result.box:
        x1, y1, x2, y2 = result.box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (115, 100, 10), max(2, max(canvas.shape[:2]) // 260))
    return canvas
