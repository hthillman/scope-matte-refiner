"""Configuration schema for Matte Refiner pipeline."""

from typing import ClassVar, Literal

from pydantic import Field

from scope.core.pipelines.base_schema import (
    BasePipelineConfig,
    ModeDefaults,
    UsageType,
    ui_field_config,
)


class MatteRefinerConfig(BasePipelineConfig):
    """Refines coarse segmentation masks into production-quality alpha mattes."""

    pipeline_id: ClassVar[str] = "matte-refiner"
    pipeline_name: ClassVar[str] = "Matte Refiner"
    pipeline_description: ClassVar[str] = (
        "Refines coarse segmentation masks into production-quality alpha mattes "
        "with hair detail and semi-transparency. Powered by ViTMatte."
    )
    supports_prompts: ClassVar[bool] = False
    modified: ClassVar[bool] = True
    usage: ClassVar[list[UsageType]] = [UsageType.PREPROCESSOR]
    estimated_vram_gb: ClassVar[float | None] = 1.0
    modes: ClassVar[dict[str, ModeDefaults]] = {
        "video": ModeDefaults(default=True),
    }

    # --- Load-time parameter (requires pipeline reload) ---

    model_variant: Literal["small", "base"] = Field(
        default="small",
        description=(
            "'small' (~90M params, faster) or 'base' (~300M params, better edge quality)"
        ),
        json_schema_extra=ui_field_config(
            is_load_param=True,
            order=0,
            label="Model Size",
        ),
    )

    # --- Runtime parameters ---

    mask_source: Literal["threshold", "input_as_mask"] = Field(
        default="threshold",
        description=(
            "'threshold': generate mask by thresholding the input frame's luminance. "
            "'input_as_mask': treat the input video as a pre-computed coarse mask "
            "(e.g. from YOLO Mask upstream)."
        ),
        json_schema_extra=ui_field_config(order=1, label="Mask Source"),
    )

    threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description=(
            "Luminance threshold for generating the coarse mask. "
            "Pixels above this value are foreground. "
            "Only used when Mask Source is 'threshold'."
        ),
        json_schema_extra=ui_field_config(order=2, label="Threshold"),
    )

    erode_kernel: int = Field(
        default=10,
        ge=1,
        le=50,
        description=(
            "Erosion kernel size — controls how much the definite foreground "
            "shrinks inward from the mask edge. Larger = more conservative foreground."
        ),
        json_schema_extra=ui_field_config(order=3, label="Foreground Erosion"),
    )

    dilate_kernel: int = Field(
        default=20,
        ge=1,
        le=100,
        description=(
            "Dilation kernel size — controls how far the unknown/transition region "
            "extends outward. Larger = wider edge refinement zone."
        ),
        json_schema_extra=ui_field_config(order=4, label="Edge Width"),
    )

    output_mode: Literal["alpha", "composited_green", "composited_black"] = Field(
        default="alpha",
        description=(
            "'alpha': grayscale alpha matte. "
            "'composited_green': foreground composited on green background. "
            "'composited_black': foreground composited on black background."
        ),
        json_schema_extra=ui_field_config(order=5, label="Output Mode"),
    )
