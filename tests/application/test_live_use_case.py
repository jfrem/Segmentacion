import base64
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from app.application.live_use_case import LiveFrameUseCase
from app.domain.errors import InvalidInputError
from app.domain.live_policy import LiveDetectionPolicy


@pytest.mark.parametrize("data", ["", "!!!", "aGVsbG8=", "data:image/png;base64,??"])
def test_unreadable_frame_does_not_detect(data):
    detector = Mock()
    with pytest.raises(InvalidInputError, match="Invalid image format"):
        LiveFrameUseCase(detector, LiveDetectionPolicy()).process(data)
    detector.detect.assert_not_called()


def test_frame_decodes_as_rgb_and_passes_confidence():
    detector, policy = Mock(), Mock()
    detector.detect.return_value = []
    image = np.full((80, 120, 3), (0, 0, 255), np.uint8)
    _, encoded = cv2.imencode(".png", image)
    data = "data:image/png;base64," + base64.b64encode(encoded).decode()
    result = LiveFrameUseCase(detector, policy).process(data)
    passed = detector.detect.call_args.args[0]
    assert list(passed[0, 0]) == [255, 0, 0]
    assert detector.detect.call_args.kwargs == {"confidence": 0.45}
    assert policy.process.call_args.args[1] == (80, 120, 3)
    assert result is policy.process.return_value
