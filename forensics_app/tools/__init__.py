"""Register course functionality here so it appears in the sidebar."""

from .channel_split import ChannelSplitTool
from .channel_swap import ChannelSwapTool
from .contrast_stretch import ContrastStretchTool
from .edge_visualization import EdgeVisualizationTool
from .grayscale import GrayscaleTool
from .histogram import HistogramTool
from .image_info import ImageInfoTool
from .masking import MaskingTool
from .registry import ToolRegistry
from .sharpen import SharpenTool
from .convolution import ConvolutionTool
from .skimage_filters import (
    GaussianFilterTool,
    MedianFilterTool,
    SobelFilterTool,
    UnsharpMaskTool,
)
from .canny import CannyEdgeTool
from .ncc import NCCTool
from .template_matching import TemplateMatchingTool
from .hog import HOGTool
from .hog_detection import HOGPersonDetectionTool
from .corners import CornerDetectionTool
from .descriptors import DescriptorTool
from .image_lookup import ImageLookupTool
from .matching import FeatureMatchingTool
from .face_detection import FaceDetectionTool, WebcamFaceDetectionTool
from .face_recognition import (
    EigenfaceBuilderTool,
    FaceRecognitionTool,
    RecognitionAccuracyTool,
)
from .bow import BowClassifyTool, BowHistogramTool, CodebookTool
from .cnn_training import CnnTrainingTool
from .cnn_classify import CnnClassifyTool
from .cnn_features import CnnFeatureExtractionTool, FeatureProjectionTool
from .unet_tools import UNetSegmentationTool, UNetTrainingTool
from .yolo_detection import YoloDetectionTool, YoloGroundTruthTool
from .yolo_training import CocoToYoloTool, YoloTrainingTool
from .clip_zero_shot import ClipZeroShotTool


def build_tool_registry() -> ToolRegistry:
    return ToolRegistry(
        [
            ImageInfoTool(),
            GrayscaleTool(),
            ChannelSplitTool(),
            ChannelSwapTool(),
            MaskingTool(),
            HistogramTool(),
            ContrastStretchTool(),
            EdgeVisualizationTool(),
            SharpenTool(),
            ConvolutionTool(),
            GaussianFilterTool(),
            MedianFilterTool(),
            SobelFilterTool(),
            UnsharpMaskTool(),
            CannyEdgeTool(),
            NCCTool(),
            TemplateMatchingTool(),
            HOGTool(),
            HOGPersonDetectionTool(),
            CornerDetectionTool(),
            DescriptorTool(),
            FeatureMatchingTool(),
            ImageLookupTool(),
            FaceDetectionTool(),
            WebcamFaceDetectionTool(),
            EigenfaceBuilderTool(),
            FaceRecognitionTool(),
            RecognitionAccuracyTool(),
            CodebookTool(),
            BowHistogramTool(),
            BowClassifyTool(),
            CnnTrainingTool(),
            CnnClassifyTool(),
            CnnFeatureExtractionTool(),
            FeatureProjectionTool(),
            UNetTrainingTool(),
            UNetSegmentationTool(),
            YoloDetectionTool(),
            CocoToYoloTool(),
            YoloTrainingTool(),
            YoloGroundTruthTool(),
            ClipZeroShotTool(),
        ]
    )


__all__ = ["ToolRegistry", "build_tool_registry"]
