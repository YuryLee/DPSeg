// Full test scenes and native-pixel crops from verified Swin-Large test predictions, including the v30 paper figures.
// Panel colors identify instances within an image. Each crop score is the best full-mask IoU among predictions scoring at least 0.50.
window.DPSEG_GALLERY = [
  {
    "id": 202532007,
    "title": {
      "zh": "白色连接器",
      "en": "Pale connectors"
    },
    "description": {
      "zh": "相近颜色的外壳彼此遮挡。对比两个小目标，一个只露出细边，另一个已有较完整的预测。",
      "en": "Pale housings overlap in the bin. One target is visible as a thin edge, while the other already has a close match from the RGB baseline."
    },
    "thumbnail": "assets/gallery/202532007-thumb.webp",
    "images": {
      "rgb": "assets/gallery/202532007-rgb.webp",
      "gt": "assets/gallery/202532007-gt.webp",
      "base": "assets/gallery/202532007-base.webp",
      "fusion": "assets/gallery/202532007-fusion.webp",
      "dpseg": "assets/gallery/202532007-dpseg.webp"
    },
    "targets": [
      {
        "id": 20253200700049,
        "title": {
          "zh": "仅露出一条细边",
          "en": "A sliver between housings"
        },
        "description": {
          "zh": "目标从两只浅色外壳之间露出。整图 RGB-D 基线与它的重叠很少，完整配置保留了一个来自切片的匹配候选。",
          "en": "Only a sliver is visible between two pale housings. The full-image RGB-D baseline barely overlaps it; the complete system retains a matching candidate from a tile."
        },
        "gtArea": 341,
        "bounds": [
          628,
          147,
          720,
          239
        ],
        "iou": {
          "base": 0.3096707818930041,
          "fusion": 0.0035169988276670576,
          "dpseg": 0.9680232558139535
        },
        "images": {
          "rgb": "assets/gallery/20253200700049-rgb.webp",
          "gt": "assets/gallery/20253200700049-gt.webp",
          "base": "assets/gallery/20253200700049-rgb.webp",
          "fusion": "assets/gallery/20253200700049-rgb.webp",
          "dpseg": "assets/gallery/20253200700049-dpseg.webp"
        }
      },
      {
        "id": 20253200700025,
        "title": {
          "zh": "外壳边缘贴合",
          "en": "Tracing a housing edge"
        },
        "description": {
          "zh": "三个模型都匹配了此目标。对照 GT 可以看到，完整配置的预测更贴合外壳的可见轮廓。",
          "en": "All three models match this target. The full system follows the visible outline of the housing most closely."
        },
        "gtArea": 952,
        "bounds": [
          548,
          166,
          635,
          253
        ],
        "iou": {
          "base": 0.8222637979420019,
          "fusion": 0.8228678537956888,
          "dpseg": 0.9958027282266527
        },
        "images": {
          "rgb": "assets/boundary-rgb.webp",
          "gt": "assets/boundary-gt.webp",
          "base": "assets/boundary-base.webp",
          "fusion": "assets/gallery/20253200700025-fusion.webp",
          "dpseg": "assets/boundary-dpseg.webp"
        }
      }
    ]
  },
  {
    "id": 202577005,
    "title": {
      "zh": "黑色连接器",
      "en": "Dark connectors"
    },
    "description": {
      "zh": "黑色外壳夹住了两处小面积可见区域，金色引脚穿过其中一个目标的边缘。",
      "en": "Two small regions remain visible between dark housings. Brass leads cross the edge of one target."
    },
    "thumbnail": "assets/gallery/202577005-thumb.webp",
    "images": {
      "rgb": "assets/gallery/202577005-rgb.webp",
      "gt": "assets/gallery/202577005-gt.webp",
      "base": "assets/gallery/202577005-base.webp",
      "fusion": "assets/gallery/202577005-fusion.webp",
      "dpseg": "assets/gallery/202577005-dpseg.webp"
    },
    "targets": [
      {
        "id": 20257700500025,
        "title": {
          "zh": "遮挡下的小目标",
          "en": "Recovered under occlusion"
        },
        "description": {
          "zh": "只有 223 个像素可见。两种基线的最佳 IoU 均低于匹配阈值，DPSeg 从切片保留了匹配预测。",
          "en": "Only 223 pixels are visible. Both baselines fall below the matching threshold, while DPSeg retains a match from a tile."
        },
        "gtArea": 223,
        "bounds": [
          501,
          515,
          573,
          587
        ],
        "iou": {
          "base": 0.08926080892608089,
          "fusion": 0.024277456647398842,
          "dpseg": 0.8705357142857143
        },
        "images": {
          "rgb": "assets/miss-base.webp",
          "gt": "assets/miss-gt.webp",
          "base": "assets/miss-base.webp",
          "fusion": "assets/miss-base.webp",
          "dpseg": "assets/miss-dpseg.webp"
        }
      },
      {
        "id": 20257700500014,
        "title": {
          "zh": "三角形可见区域",
          "en": "A triangular fragment"
        },
        "description": {
          "zh": "两只黑色外壳间露出一个窄角。RGB-D 基线已能匹配，完整配置更好地覆盖了这一小块可见区域。",
          "en": "A narrow corner remains visible between two dark housings. The RGB-D baseline matches it, and the full system covers the fragment more closely."
        },
        "gtArea": 467,
        "bounds": [
          535,
          401,
          616,
          482
        ],
        "iou": {
          "base": 0.4626334519572954,
          "fusion": 0.5463786531130876,
          "dpseg": 0.9177215189873418
        },
        "images": {
          "rgb": "assets/gallery/20257700500014-rgb.webp",
          "gt": "assets/gallery/20257700500014-gt.webp",
          "base": "assets/gallery/20257700500014-rgb.webp",
          "fusion": "assets/gallery/20257700500014-fusion.webp",
          "dpseg": "assets/gallery/20257700500014-dpseg.webp"
        }
      }
    ]
  },
  {
    "id": 202553006,
    "title": {
      "zh": "横向料箱",
      "en": "Wide bin"
    },
    "description": {
      "zh": "同一料箱中的三个目标表现不同。两个在 DPSeg 中与 GT 高度重合，另一个在加入完整推理流程后失去匹配。",
      "en": "Three targets in the same bin show different outcomes. Two match their annotations closely with DPSeg; a third loses the match obtained by the RGB-D baseline."
    },
    "thumbnail": "assets/gallery/202553006-thumb.webp",
    "images": {
      "rgb": "assets/gallery/202553006-rgb.webp",
      "gt": "assets/gallery/202553006-gt.webp",
      "base": "assets/gallery/202553006-base.webp",
      "fusion": "assets/gallery/202553006-fusion.webp",
      "dpseg": "assets/gallery/202553006-dpseg.webp"
    },
    "targets": [
      {
        "id": 20255300600089,
        "title": {
          "zh": "分段可见的边缘",
          "en": "A partly hidden edge"
        },
        "description": {
          "zh": "被前方外壳遮住后，只露出数段边缘。对照青绿色 GT，完整配置给出的轮廓与参考掩码更接近。",
          "en": "The front housing hides all but several edge fragments. The full system follows the teal reference mask more closely."
        },
        "gtArea": 793,
        "bounds": [
          428,
          257,
          548,
          377
        ],
        "iou": {
          "base": 0.21798689696247767,
          "fusion": 0.724223602484472,
          "dpseg": 0.9598997493734336
        },
        "images": {
          "rgb": "assets/gallery/20255300600089-rgb.webp",
          "gt": "assets/gallery/20255300600089-gt.webp",
          "base": "assets/gallery/20255300600089-rgb.webp",
          "fusion": "assets/gallery/20255300600089-fusion.webp",
          "dpseg": "assets/gallery/20255300600089-dpseg.webp"
        }
      },
      {
        "id": 20255300600072,
        "title": {
          "zh": "近乎完整的匹配",
          "en": "A near-exact match"
        },
        "description": {
          "zh": "这片三角形可见区域在三组配置中均得到匹配。完整配置与 GT 的重叠接近 1。",
          "en": "All three configurations match this triangular patch. The full system’s prediction almost exactly overlaps the ground truth."
        },
        "gtArea": 534,
        "bounds": [
          184,
          715,
          256,
          787
        ],
        "iou": {
          "base": 0.6946666666666667,
          "fusion": 0.9504587155963303,
          "dpseg": 0.99812734082397
        },
        "images": {
          "rgb": "assets/gallery/20255300600072-rgb.webp",
          "gt": "assets/gallery/20255300600072-gt.webp",
          "base": "assets/gallery/20255300600072-base.webp",
          "fusion": "assets/gallery/20255300600072-fusion.webp",
          "dpseg": "assets/gallery/20255300600072-dpseg.webp"
        }
      },
      {
        "id": 20255300600036,
        "title": {
          "zh": "匹配退化",
          "en": "A lost match"
        },
        "description": {
          "zh": "RGB-D 基线能匹配 GT，完整配置在此目标上退化，最佳 IoU 跌至 0.0010。",
          "en": "The RGB-D baseline matches the annotated instance. For the full system, the best IoU drops to 0.0010."
        },
        "gtArea": 738,
        "bounds": [
          405,
          380,
          477,
          452
        ],
        "iou": {
          "base": 0.3412144008597528,
          "fusion": 0.6068085106382979,
          "dpseg": 0.001016002032004064
        },
        "images": {
          "rgb": "assets/gallery/20255300600036-rgb.webp",
          "gt": "assets/gallery/20255300600036-gt.webp",
          "base": "assets/gallery/20255300600036-rgb.webp",
          "fusion": "assets/gallery/20255300600036-fusion.webp",
          "dpseg": "assets/gallery/20255300600036-rgb.webp"
        }
      }
    ]
  },
  {
    "id": 202358007,
    "title": {
      "zh": "密集引脚",
      "en": "Dense pins"
    },
    "description": {
      "zh": "多排细密引脚重叠。局部标出了一个完整推理流程仍未匹配的小目标。",
      "en": "Rows of narrow pins overlap. The crop isolates one small target that the full pipeline still misses."
    },
    "thumbnail": "assets/gallery/202358007-thumb.webp",
    "images": {
      "rgb": "assets/gallery/202358007-rgb.webp",
      "gt": "assets/gallery/202358007-gt.webp",
      "base": "assets/gallery/202358007-base.webp",
      "fusion": "assets/gallery/202358007-fusion.webp",
      "dpseg": "assets/gallery/202358007-dpseg.webp"
    },
    "targets": [
      {
        "id": 20235800700082,
        "title": {
          "zh": "引脚间的漏分割",
          "en": "Missed between rows of pins"
        },
        "description": {
          "zh": "标注实例横跨多根细引脚。三个模型都没有达到 IoU 0.50，预测栏按展示规则仅显示原图。",
          "en": "The annotated instance spans several thin pins. All three models fall below 0.50 IoU, so their prediction panels show the RGB crop alone."
        },
        "gtArea": 1022,
        "bounds": [
          597,
          782,
          771,
          956
        ],
        "iou": {
          "base": 0.4323453608247423,
          "fusion": 0.3543046357615894,
          "dpseg": 0.09540150995195608
        },
        "images": {
          "rgb": "assets/failure-base.webp",
          "gt": "assets/failure-gt.webp",
          "base": "assets/failure-base.webp",
          "fusion": "assets/failure-base.webp",
          "dpseg": "assets/failure-base.webp"
        }
      }
    ]
  },
  {
    "id": 202596001,
    "title": {
      "zh": "带孔料箱",
      "en": "Slotted bin"
    },
    "description": {
      "zh": "黄铜色和棕色元件堆在料箱里，从侧壁开孔只能看到目标的一小部分。",
      "en": "Brass-colored and brown components fill the bin. Only a small part of the selected instance is visible through a slot in the side wall."
    },
    "thumbnail": "assets/gallery/202596001-thumb.webp",
    "images": {
      "rgb": "assets/gallery/202596001-rgb.webp",
      "gt": "assets/gallery/202596001-gt.webp",
      "base": "assets/gallery/202596001-base.webp",
      "fusion": "assets/gallery/202596001-fusion.webp",
      "dpseg": "assets/gallery/202596001-dpseg.webp"
    },
    "targets": [
      {
        "id": 20259600100014,
        "title": {
          "zh": "箱壁开孔后的目标",
          "en": "Through the side slot"
        },
        "description": {
          "zh": "从箱壁开孔露出的区域只有 213 个像素。两种基线的最佳 IoU 都低于 0.50，DPSeg 对这片可见区域的 IoU 为 0.9953。",
          "en": "Only 213 pixels of this instance are visible through the slot. Both baselines fall below 0.50 IoU, while DPSeg reaches 0.9953 for the visible region."
        },
        "gtArea": 213,
        "bounds": [
          324,
          741,
          396,
          813
        ],
        "iou": {
          "base": 0.3891402714932127,
          "fusion": 0.4063926940639269,
          "dpseg": 0.9953271028037384
        },
        "images": {
          "rgb": "assets/gallery/20259600100014-rgb.webp",
          "gt": "assets/gallery/20259600100014-gt.webp",
          "base": "assets/gallery/20259600100014-rgb.webp",
          "fusion": "assets/gallery/20259600100014-rgb.webp",
          "dpseg": "assets/gallery/20259600100014-dpseg.webp"
        }
      }
    ]
  },
  {
    "id": 202436006,
    "title": {
      "zh": "绿色接线端子",
      "en": "Green terminal blocks"
    },
    "description": {
      "zh": "绿色接线端子密集堆叠，许多外壳颜色相近。可用 GT 轮廓核对局部预测。",
      "en": "Green terminal blocks are piled together, with similar colors on adjacent housings. The ground truth outlines the target in the crop."
    },
    "thumbnail": "assets/gallery/202436006-thumb.webp",
    "images": {
      "rgb": "assets/gallery/202436006-rgb.webp",
      "gt": "assets/gallery/202436006-gt.webp",
      "base": "assets/gallery/202436006-base.webp",
      "fusion": "assets/gallery/202436006-fusion.webp",
      "dpseg": "assets/gallery/202436006-dpseg.webp"
    },
    "targets": [
      {
        "id": 20243600600033,
        "title": {
          "zh": "相邻绿色外壳",
          "en": "Neighboring green housings"
        },
        "description": {
          "zh": "这枚接线端子占 5,896 个像素，作为中等尺寸实例对照。青绿色标注显示了它与相邻外壳的分界。",
          "en": "This terminal block covers 5,896 pixels and serves as a medium-size comparison. The teal annotation marks its boundary against neighboring housings."
        },
        "gtArea": 5896,
        "bounds": [
          420,
          616,
          572,
          768
        ],
        "iou": {
          "base": 0.9875420875420875,
          "fusion": 0.9910729324574701,
          "dpseg": 1.0
        },
        "images": {
          "rgb": "assets/gallery/20243600600033-rgb.webp",
          "gt": "assets/gallery/20243600600033-gt.webp",
          "base": "assets/gallery/20243600600033-base.webp",
          "fusion": "assets/gallery/20243600600033-fusion.webp",
          "dpseg": "assets/gallery/20243600600033-dpseg.webp"
        }
      }
    ]
  }
];
