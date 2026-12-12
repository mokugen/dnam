struct type_6_ {
    member: array<f32>,
}

struct type_10_ {
    member: array<vec4<f32>>,
}

struct type_18_ {
    member: u32,
    member_1_: u32,
    member_2_: u32,
    member_3_: u32,
    member_4_: u32,
    member_5_: u32,
    member_6_: u32,
    member_7_: u32,
}

struct type_19_ {
    member: type_18_,
}

struct type_21_ {
    member: f32,
    member_1_: f32,
}

var<private> wg_id_1_: vec3<u32>;
var<private> sg_lid_1_: u32;
var<private> local_id_1_: vec3<u32>;
@group(0) @binding(0) 
var<uniform> uniforms: type_19_;
@group(0) @binding(1) 
var<storage> l2_taps: type_10_;
@group(0) @binding(2) 
var<storage> l4_taps: type_10_;
@group(0) @binding(3) 
var<storage> readout_params: type_10_;
@group(0) @binding(4) 
var<storage> dry_or_upstream_adj: type_10_;
@group(0) @binding(5) 
var<storage, read_write> primary_out: type_6_;
@group(0) @binding(6) 
var<storage, read_write> l4_adj_out: type_10_;
@group(0) @binding(7) 
var<storage, read_write> weight_grads: type_10_;
var<workgroup> buf_l: array<f32, 320>;
var<workgroup> buf_r: array<f32, 320>;

fn function_() {
    var local: array<f32, 8>;
    var local_1_: array<f32, 16>;
    var local_2_: array<f32, 6>;
    var local_3_: array<f32, 8>;
    var local_4_: array<f32, 16>;
    var local_5_: array<f32, 6>;
    var local_6_: array<f32, 8>;
    var local_7_: array<f32, 16>;
    var local_8_: array<f32, 6>;
    var local_9_: array<f32, 8>;
    var local_10_: array<f32, 16>;
    var local_11_: array<f32, 6>;
    var local_12_: array<f32, 8>;
    var local_13_: array<f32, 16>;
    var local_14_: array<f32, 6>;
    var local_15_: array<f32, 8>;
    var local_16_: array<f32, 16>;
    var local_17_: array<f32, 6>;
    var local_18_: array<vec4<f32>, 3>;
    var local_19_: array<vec4<f32>, 3>;
    var local_20_: array<f32, 8>;
    var local_21_: array<f32, 16>;
    var local_22_: array<f32, 6>;
    var local_23_: array<f32, 8>;
    var local_24_: array<f32, 16>;
    var local_25_: array<f32, 6>;
    var local_26_: array<f32, 8>;
    var local_27_: array<f32, 16>;
    var local_28_: array<f32, 6>;
    var local_29_: array<f32, 8>;
    var local_30_: array<f32, 16>;
    var local_31_: array<f32, 6>;
    var phi_12057_: bool;
    var phi_261_: u32;
    var phi_285_: u32;
    var phi_312_: vec4<f32>;
    var phi_323_: f32;
    var phi_340_: vec4<f32>;
    var phi_351_: f32;
    var phi_352_: f32;
    var phi_363_: bool;
    var phi_379_: bool;
    var phi_386_: type_21_;
    var phi_387_: type_21_;
    var phi_404_: vec4<f32>;
    var phi_415_: f32;
    var phi_432_: vec4<f32>;
    var phi_443_: f32;
    var phi_444_: f32;
    var phi_455_: bool;
    var phi_471_: bool;
    var phi_478_: type_21_;
    var phi_479_: type_21_;
    var phi_480_: bool;
    var phi_484_: type_21_;
    var phi_485_: type_21_;
    var phi_533_: u32;
    var phi_560_: vec4<f32>;
    var phi_571_: f32;
    var phi_588_: vec4<f32>;
    var phi_599_: f32;
    var phi_600_: f32;
    var phi_611_: bool;
    var phi_627_: bool;
    var phi_634_: type_21_;
    var phi_635_: type_21_;
    var phi_652_: vec4<f32>;
    var phi_663_: f32;
    var phi_680_: vec4<f32>;
    var phi_691_: f32;
    var phi_692_: f32;
    var phi_703_: bool;
    var phi_719_: bool;
    var phi_726_: type_21_;
    var phi_727_: type_21_;
    var phi_728_: bool;
    var phi_732_: type_21_;
    var phi_733_: type_21_;
    var phi_738_: type_21_;
    var phi_807_: u32;
    var phi_810_: f32;
    var phi_808_: u32;
    var phi_811_: f32;
    var phi_12107_: bool;
    var local_32_: f32;
    var phi_858_: bool;
    var phi_898_: u32;
    var phi_901_: f32;
    var phi_899_: u32;
    var phi_902_: f32;
    var phi_12104_: bool;
    var local_33_: f32;
    var phi_949_: bool;
    var phi_989_: u32;
    var phi_992_: f32;
    var phi_990_: u32;
    var phi_993_: f32;
    var phi_12047_: bool;
    var local_34_: f32;
    var phi_1040_: bool;
    var phi_1063_: bool;
    var phi_12120_: bool;
    var phi_1069_: f32;
    var phi_12117_: bool;
    var phi_1070_: f32;
    var phi_12114_: bool;
    var phi_1071_: f32;
    var phi_1122_: u32;
    var phi_1125_: f32;
    var phi_1123_: u32;
    var phi_1126_: f32;
    var phi_12128_: bool;
    var local_35_: f32;
    var phi_1173_: bool;
    var phi_1213_: u32;
    var phi_1216_: f32;
    var phi_1214_: u32;
    var phi_1217_: f32;
    var phi_12125_: bool;
    var local_36_: f32;
    var phi_1264_: bool;
    var phi_1304_: u32;
    var phi_1307_: f32;
    var phi_1305_: u32;
    var phi_1308_: f32;
    var phi_12110_: bool;
    var local_37_: f32;
    var phi_1355_: bool;
    var phi_1378_: bool;
    var phi_12144_: bool;
    var phi_1384_: f32;
    var phi_12141_: bool;
    var phi_1385_: f32;
    var phi_12138_: bool;
    var phi_1386_: f32;
    var phi_12136_: bool;
    var phi_12135_: bool;
    var phi_12134_: bool;
    var phi_12133_: bool;
    var phi_12132_: bool;
    var phi_262_: u32;
    var phi_12131_: bool;
    var phi_1479_: vec4<f32>;
    var phi_1480_: vec4<f32>;
    var phi_1492_: bool;
    var phi_1519_: bool;
    var phi_1525_: f32;
    var phi_1564_: vec4<f32>;
    var phi_1565_: vec4<f32>;
    var phi_1566_: vec4<f32>;
    var phi_1578_: bool;
    var phi_1604_: bool;
    var phi_1610_: f32;
    var phi_1666_: u32;
    var phi_1669_: f32;
    var phi_1667_: u32;
    var phi_1670_: f32;
    var phi_12024_: bool;
    var local_38_: f32;
    var phi_1717_: bool;
    var phi_1757_: u32;
    var phi_1760_: f32;
    var phi_1758_: u32;
    var phi_1761_: f32;
    var phi_12021_: bool;
    var local_39_: f32;
    var phi_1808_: bool;
    var phi_1848_: u32;
    var phi_1851_: f32;
    var phi_1849_: u32;
    var phi_1852_: f32;
    var phi_11999_: bool;
    var local_40_: f32;
    var phi_1899_: bool;
    var phi_1922_: bool;
    var phi_12036_: bool;
    var phi_1928_: f32;
    var phi_12033_: bool;
    var phi_1929_: f32;
    var phi_12030_: bool;
    var phi_1930_: f32;
    var phi_1968_: u32;
    var phi_1971_: f32;
    var phi_1969_: u32;
    var phi_1972_: f32;
    var phi_12044_: bool;
    var local_41_: f32;
    var phi_2019_: bool;
    var phi_2059_: u32;
    var phi_2062_: f32;
    var phi_2060_: u32;
    var phi_2063_: f32;
    var phi_12041_: bool;
    var local_42_: f32;
    var phi_2110_: bool;
    var phi_2150_: u32;
    var phi_2153_: f32;
    var phi_2151_: u32;
    var phi_2154_: f32;
    var phi_12027_: bool;
    var local_43_: f32;
    var phi_2201_: bool;
    var phi_2224_: bool;
    var phi_2230_: f32;
    var phi_2231_: f32;
    var phi_2232_: f32;
    var phi_2233_: f32;
    var phi_2425_: u32;
    var phi_2444_: vec4<f32>;
    var phi_2445_: vec4<f32>;
    var phi_2457_: bool;
    var phi_2483_: bool;
    var phi_2489_: f32;
    var phi_2527_: bool;
    var phi_2533_: f32;
    var phi_2564_: bool;
    var phi_2573_: u32;
    var phi_2576_: f32;
    var phi_2574_: u32;
    var phi_2577_: f32;
    var phi_11403_: bool;
    var local_44_: f32;
    var phi_2622_: bool;
    var phi_11415_: bool;
    var phi_2628_: f32;
    var phi_2657_: bool;
    var phi_2666_: u32;
    var phi_2669_: f32;
    var phi_2667_: u32;
    var phi_2670_: f32;
    var phi_11400_: bool;
    var local_45_: f32;
    var phi_2715_: bool;
    var phi_11421_: bool;
    var phi_2721_: f32;
    var phi_2750_: bool;
    var phi_2759_: u32;
    var phi_2762_: f32;
    var phi_2760_: u32;
    var phi_2763_: f32;
    var phi_11387_: bool;
    var local_46_: f32;
    var phi_2808_: bool;
    var phi_11427_: bool;
    var phi_2814_: f32;
    var phi_11426_: bool;
    var phi_2815_: f32;
    var phi_11420_: bool;
    var phi_2816_: f32;
    var phi_11414_: bool;
    var phi_2817_: f32;
    var phi_11410_: bool;
    var phi_2818_: f32;
    var phi_11409_: bool;
    var phi_2819_: f32;
    var phi_2852_: bool;
    var phi_2858_: f32;
    var phi_2889_: bool;
    var phi_2898_: u32;
    var phi_2901_: f32;
    var phi_2899_: u32;
    var phi_2902_: f32;
    var phi_11435_: bool;
    var local_47_: f32;
    var phi_2947_: bool;
    var phi_11449_: bool;
    var phi_2953_: f32;
    var phi_2982_: bool;
    var phi_2991_: u32;
    var phi_2994_: f32;
    var phi_2992_: u32;
    var phi_2995_: f32;
    var phi_11432_: bool;
    var local_48_: f32;
    var phi_3040_: bool;
    var phi_11455_: bool;
    var phi_3046_: f32;
    var phi_3075_: bool;
    var phi_3084_: u32;
    var phi_3087_: f32;
    var phi_3085_: u32;
    var phi_3088_: f32;
    var phi_11406_: bool;
    var local_49_: f32;
    var phi_3133_: bool;
    var phi_11461_: bool;
    var phi_3139_: f32;
    var phi_11460_: bool;
    var phi_3140_: f32;
    var phi_11454_: bool;
    var phi_3141_: f32;
    var phi_11448_: bool;
    var phi_3142_: f32;
    var phi_11444_: bool;
    var phi_3143_: f32;
    var phi_11443_: bool;
    var phi_3144_: f32;
    var phi_11442_: bool;
    var phi_3145_: f32;
    var phi_3186_: bool;
    var phi_3192_: f32;
    var phi_3223_: bool;
    var phi_3232_: u32;
    var phi_3235_: f32;
    var phi_3233_: u32;
    var phi_3236_: f32;
    var phi_11469_: bool;
    var local_50_: f32;
    var phi_3281_: bool;
    var phi_11483_: bool;
    var phi_3287_: f32;
    var phi_3316_: bool;
    var phi_3325_: u32;
    var phi_3328_: f32;
    var phi_3326_: u32;
    var phi_3329_: f32;
    var phi_11466_: bool;
    var local_51_: f32;
    var phi_3374_: bool;
    var phi_11489_: bool;
    var phi_3380_: f32;
    var phi_3409_: bool;
    var phi_3418_: u32;
    var phi_3421_: f32;
    var phi_3419_: u32;
    var phi_3422_: f32;
    var phi_11438_: bool;
    var local_52_: f32;
    var phi_3467_: bool;
    var phi_11495_: bool;
    var phi_3473_: f32;
    var phi_11494_: bool;
    var phi_3474_: f32;
    var phi_11488_: bool;
    var phi_3475_: f32;
    var phi_11482_: bool;
    var phi_3476_: f32;
    var phi_11478_: bool;
    var phi_3477_: f32;
    var phi_11477_: bool;
    var phi_3478_: f32;
    var phi_11476_: bool;
    var phi_3480_: f32;
    var phi_3481_: bool;
    var phi_3524_: bool;
    var phi_3530_: f32;
    var phi_3561_: bool;
    var phi_3570_: u32;
    var phi_3573_: f32;
    var phi_3571_: u32;
    var phi_3574_: f32;
    var phi_11503_: bool;
    var local_53_: f32;
    var phi_3619_: bool;
    var phi_11582_: bool;
    var phi_3625_: f32;
    var phi_3654_: bool;
    var phi_3663_: u32;
    var phi_3666_: f32;
    var phi_3664_: u32;
    var phi_3667_: f32;
    var phi_11500_: bool;
    var local_54_: f32;
    var phi_3712_: bool;
    var phi_11588_: bool;
    var phi_3718_: f32;
    var phi_3747_: bool;
    var phi_3756_: u32;
    var phi_3759_: f32;
    var phi_3757_: u32;
    var phi_3760_: f32;
    var phi_11472_: bool;
    var local_55_: f32;
    var phi_3805_: bool;
    var phi_11594_: bool;
    var phi_3811_: f32;
    var phi_11593_: bool;
    var phi_3812_: f32;
    var phi_11587_: bool;
    var phi_3813_: f32;
    var phi_11581_: bool;
    var phi_3814_: f32;
    var phi_11577_: bool;
    var phi_3815_: f32;
    var phi_11576_: bool;
    var phi_3816_: f32;
    var phi_11575_: bool;
    var phi_3818_: f32;
    var phi_3819_: bool;
    var phi_11574_: bool;
    var phi_3820_: f32;
    var phi_3821_: bool;
    var phi_3838_: vec4<f32>;
    var phi_3851_: vec4<f32>;
    var phi_3864_: vec4<f32>;
    var phi_3880_: vec4<f32>;
    var phi_3893_: vec4<f32>;
    var phi_3906_: vec4<f32>;
    var phi_3919_: vec4<f32>;
    var phi_3932_: vec4<f32>;
    var phi_3945_: vec4<f32>;
    var phi_3961_: vec4<f32>;
    var phi_3974_: vec4<f32>;
    var phi_3987_: vec4<f32>;
    var phi_4000_: vec4<f32>;
    var phi_4012_: bool;
    var phi_4039_: vec4<f32>;
    var phi_4052_: vec4<f32>;
    var phi_4065_: vec4<f32>;
    var phi_4077_: vec4<f32>;
    var phi_4090_: vec4<f32>;
    var phi_4103_: vec4<f32>;
    var phi_4180_: vec4<f32>;
    var phi_4193_: vec4<f32>;
    var phi_4206_: vec4<f32>;
    var phi_4260_: f32;
    var phi_4282_: bool;
    var phi_4298_: bool;
    var phi_4314_: bool;
    var phi_4330_: bool;
    var phi_4366_: bool;
    var phi_4382_: bool;
    var phi_4398_: bool;
    var phi_4414_: bool;
    var phi_4450_: bool;
    var phi_4466_: bool;
    var phi_4482_: bool;
    var phi_4498_: bool;
    var phi_4516_: u32;
    var phi_4550_: bool;
    var phi_4566_: bool;
    var phi_4582_: bool;
    var phi_4598_: bool;
    var phi_4517_: u32;
    var phi_11506_: bool;
    var phi_4665_: vec4<f32>;
    var phi_4678_: vec4<f32>;
    var phi_4691_: vec4<f32>;
    var phi_4704_: vec4<f32>;
    var phi_4717_: vec4<f32>;
    var phi_4730_: vec4<f32>;
    var phi_4808_: vec4<f32>;
    var phi_4821_: vec4<f32>;
    var phi_4834_: vec4<f32>;
    var phi_4888_: f32;
    var phi_4911_: bool;
    var phi_4927_: bool;
    var phi_4943_: bool;
    var phi_4959_: bool;
    var phi_4995_: bool;
    var phi_5011_: bool;
    var phi_5027_: bool;
    var phi_5043_: bool;
    var phi_5079_: bool;
    var phi_5095_: bool;
    var phi_5111_: bool;
    var phi_5127_: bool;
    var phi_5145_: u32;
    var phi_5179_: bool;
    var phi_5195_: bool;
    var phi_5211_: bool;
    var phi_5227_: bool;
    var phi_5146_: u32;
    var phi_11599_: bool;
    var phi_11661_: bool;
    var phi_5280_: f32;
    var phi_5281_: array<vec4<f32>, 3>;
    var phi_5282_: array<vec4<f32>, 3>;
    var phi_11660_: bool;
    var phi_5283_: f32;
    var phi_5284_: array<vec4<f32>, 3>;
    var phi_5285_: array<vec4<f32>, 3>;
    var phi_5286_: array<vec4<f32>, 3>;
    var phi_5287_: array<vec4<f32>, 3>;
    var phi_5308_: bool;
    var phi_5324_: bool;
    var phi_5351_: u32;
    var phi_5352_: u32;
    var phi_11651_: bool;
    var phi_5412_: bool;
    var phi_5430_: bool;
    var phi_5449_: bool;
    var phi_5465_: bool;
    var phi_5492_: u32;
    var phi_5493_: u32;
    var phi_11662_: bool;
    var phi_5553_: bool;
    var phi_5571_: bool;
    var phi_5607_: bool;
    var phi_5623_: bool;
    var phi_5650_: u32;
    var phi_5651_: u32;
    var phi_11675_: bool;
    var phi_5711_: bool;
    var phi_5729_: bool;
    var phi_5748_: bool;
    var phi_5764_: bool;
    var phi_5791_: u32;
    var phi_5792_: u32;
    var phi_11690_: bool;
    var phi_5852_: bool;
    var phi_5870_: bool;
    var phi_5906_: bool;
    var phi_5922_: bool;
    var phi_5949_: u32;
    var phi_5950_: u32;
    var phi_11703_: bool;
    var phi_6010_: bool;
    var phi_6028_: bool;
    var phi_6047_: bool;
    var phi_6063_: bool;
    var phi_6090_: u32;
    var phi_6091_: u32;
    var phi_11718_: bool;
    var phi_6151_: bool;
    var phi_6169_: bool;
    var phi_6205_: bool;
    var phi_6221_: bool;
    var phi_6248_: u32;
    var phi_6249_: u32;
    var phi_11731_: bool;
    var phi_6309_: bool;
    var phi_6327_: bool;
    var phi_6346_: bool;
    var phi_6362_: bool;
    var phi_6389_: u32;
    var phi_6390_: u32;
    var phi_11746_: bool;
    var phi_6450_: bool;
    var phi_6468_: bool;
    var phi_6504_: bool;
    var phi_6520_: bool;
    var phi_6547_: u32;
    var phi_6548_: u32;
    var phi_11759_: bool;
    var phi_6608_: bool;
    var phi_6626_: bool;
    var phi_6645_: bool;
    var phi_6661_: bool;
    var phi_6688_: u32;
    var phi_6689_: u32;
    var phi_11774_: bool;
    var phi_6749_: bool;
    var phi_6767_: bool;
    var phi_6803_: bool;
    var phi_6819_: bool;
    var phi_6846_: u32;
    var phi_6847_: u32;
    var phi_11787_: bool;
    var phi_6907_: bool;
    var phi_6925_: bool;
    var phi_6944_: bool;
    var phi_6960_: bool;
    var phi_6987_: u32;
    var phi_6988_: u32;
    var phi_11802_: bool;
    var phi_7048_: bool;
    var phi_7066_: bool;
    var phi_7105_: bool;
    var phi_7121_: bool;
    var phi_7148_: u32;
    var phi_7149_: u32;
    var phi_11815_: bool;
    var phi_7209_: bool;
    var phi_7227_: bool;
    var phi_7246_: bool;
    var phi_7262_: bool;
    var phi_7289_: u32;
    var phi_7290_: u32;
    var phi_11830_: bool;
    var phi_7350_: bool;
    var phi_7368_: bool;
    var phi_7404_: bool;
    var phi_7420_: bool;
    var phi_7447_: u32;
    var phi_7448_: u32;
    var phi_11843_: bool;
    var phi_7508_: bool;
    var phi_7526_: bool;
    var phi_7545_: bool;
    var phi_7561_: bool;
    var phi_7588_: u32;
    var phi_7589_: u32;
    var phi_11858_: bool;
    var phi_7649_: bool;
    var phi_7667_: bool;
    var phi_7703_: bool;
    var phi_7719_: bool;
    var phi_7746_: u32;
    var phi_7747_: u32;
    var phi_11871_: bool;
    var phi_7807_: bool;
    var phi_7825_: bool;
    var phi_7844_: bool;
    var phi_7860_: bool;
    var phi_7887_: u32;
    var phi_7888_: u32;
    var phi_11886_: bool;
    var phi_7948_: bool;
    var phi_7966_: bool;
    var phi_8002_: bool;
    var phi_8018_: bool;
    var phi_8045_: u32;
    var phi_8046_: u32;
    var phi_11899_: bool;
    var phi_8106_: bool;
    var phi_8124_: bool;
    var phi_8143_: bool;
    var phi_8159_: bool;
    var phi_8186_: u32;
    var phi_8187_: u32;
    var phi_11914_: bool;
    var phi_8247_: bool;
    var phi_8265_: bool;
    var phi_8301_: bool;
    var phi_8317_: bool;
    var phi_8344_: u32;
    var phi_8345_: u32;
    var phi_11927_: bool;
    var phi_8405_: bool;
    var phi_8423_: bool;
    var phi_8442_: bool;
    var phi_8458_: bool;
    var phi_8485_: u32;
    var phi_8486_: u32;
    var phi_11942_: bool;
    var phi_8546_: bool;
    var phi_8564_: bool;
    var phi_8600_: bool;
    var phi_8616_: bool;
    var phi_8643_: u32;
    var phi_8644_: u32;
    var phi_11955_: bool;
    var phi_8704_: bool;
    var phi_8722_: bool;
    var phi_8741_: bool;
    var phi_8757_: bool;
    var phi_8784_: u32;
    var phi_8785_: u32;
    var phi_11970_: bool;
    var phi_8845_: bool;
    var phi_8863_: bool;
    var phi_11992_: bool;
    var phi_8895_: bool;
    var phi_8938_: u32;
    var phi_8939_: u32;
    var phi_11983_: bool;
    var phi_8999_: bool;
    var phi_9073_: u32;
    var phi_9076_: f32;
    var phi_9078_: f32;
    var phi_9101_: vec4<f32>;
    var phi_9113_: bool;
    var phi_9133_: vec4<f32>;
    var phi_9146_: vec4<f32>;
    var phi_9159_: vec4<f32>;
    var phi_9172_: vec4<f32>;
    var phi_9185_: vec4<f32>;
    var phi_9198_: vec4<f32>;
    var phi_9265_: vec4<f32>;
    var phi_9278_: vec4<f32>;
    var phi_9291_: vec4<f32>;
    var phi_9303_: vec4<f32>;
    var phi_9316_: vec4<f32>;
    var phi_9329_: vec4<f32>;
    var phi_9377_: f32;
    var phi_9390_: bool;
    var phi_9412_: vec4<f32>;
    var phi_9425_: vec4<f32>;
    var phi_9438_: vec4<f32>;
    var phi_9451_: vec4<f32>;
    var phi_9464_: vec4<f32>;
    var phi_9477_: vec4<f32>;
    var phi_9545_: vec4<f32>;
    var phi_9558_: vec4<f32>;
    var phi_9571_: vec4<f32>;
    var phi_9584_: vec4<f32>;
    var phi_9597_: vec4<f32>;
    var phi_9610_: vec4<f32>;
    var phi_9658_: f32;
    var phi_9671_: bool;
    var phi_9678_: f32;
    var phi_9074_: u32;
    var phi_9077_: f32;
    var phi_9079_: f32;
    var phi_11266_: bool;
    var local_56_: f32;
    var phi_9690_: bool;
    var local_57_: f32;
    var phi_9706_: bool;
    var phi_11329_: bool;
    var phi_9713_: type_21_;
    var phi_9757_: u32;
    var phi_9760_: f32;
    var phi_9762_: f32;
    var phi_9785_: vec4<f32>;
    var phi_9797_: bool;
    var phi_9817_: vec4<f32>;
    var phi_9830_: vec4<f32>;
    var phi_9843_: vec4<f32>;
    var phi_9856_: vec4<f32>;
    var phi_9869_: vec4<f32>;
    var phi_9882_: vec4<f32>;
    var phi_9949_: vec4<f32>;
    var phi_9962_: vec4<f32>;
    var phi_9975_: vec4<f32>;
    var phi_9987_: vec4<f32>;
    var phi_10000_: vec4<f32>;
    var phi_10013_: vec4<f32>;
    var phi_10061_: f32;
    var phi_10074_: bool;
    var phi_10096_: vec4<f32>;
    var phi_10109_: vec4<f32>;
    var phi_10122_: vec4<f32>;
    var phi_10135_: vec4<f32>;
    var phi_10148_: vec4<f32>;
    var phi_10161_: vec4<f32>;
    var phi_10229_: vec4<f32>;
    var phi_10242_: vec4<f32>;
    var phi_10255_: vec4<f32>;
    var phi_10268_: vec4<f32>;
    var phi_10281_: vec4<f32>;
    var phi_10294_: vec4<f32>;
    var phi_10342_: f32;
    var phi_10355_: bool;
    var phi_10362_: f32;
    var phi_9758_: u32;
    var phi_9761_: f32;
    var phi_9763_: f32;
    var phi_11305_: bool;
    var local_58_: f32;
    var phi_10374_: bool;
    var local_59_: f32;
    var phi_10390_: bool;
    var phi_11356_: bool;
    var phi_10397_: type_21_;
    var phi_11355_: bool;
    var phi_10402_: type_21_;
    var phi_11353_: bool;
    var phi_11352_: bool;
    var phi_10469_: u32;
    var phi_10472_: f32;
    var phi_10470_: u32;
    var phi_10473_: f32;
    var phi_11364_: bool;
    var local_60_: f32;
    var phi_10520_: bool;
    var phi_10560_: u32;
    var phi_10563_: f32;
    var phi_10561_: u32;
    var phi_10564_: f32;
    var phi_11361_: bool;
    var local_61_: f32;
    var phi_10611_: bool;
    var phi_10651_: u32;
    var phi_10654_: f32;
    var phi_10652_: u32;
    var phi_10655_: f32;
    var phi_11349_: bool;
    var local_62_: f32;
    var phi_10702_: bool;
    var phi_10725_: bool;
    var phi_11376_: bool;
    var phi_10731_: f32;
    var phi_11373_: bool;
    var phi_10732_: f32;
    var phi_11370_: bool;
    var phi_10733_: f32;
    var phi_10783_: u32;
    var phi_10786_: f32;
    var phi_10784_: u32;
    var phi_10787_: f32;
    var phi_11384_: bool;
    var local_63_: f32;
    var phi_10834_: bool;
    var phi_10874_: u32;
    var phi_10877_: f32;
    var phi_10875_: u32;
    var phi_10878_: f32;
    var phi_11381_: bool;
    var local_64_: f32;
    var phi_10925_: bool;
    var phi_10965_: u32;
    var phi_10968_: f32;
    var phi_10966_: u32;
    var phi_10969_: f32;
    var phi_11367_: bool;
    var local_65_: f32;
    var phi_11016_: bool;
    var phi_11039_: bool;
    var phi_11045_: f32;
    var phi_11046_: f32;
    var phi_11047_: f32;

    switch bitcast<i32>(0u) {
        default: {
            let _e124_ = wg_id_1_;
            let _e125_ = local_id_1_;
            let _e126_ = sg_lid_1_;
            let _e128_ = arrayLength((&l2_taps.member));
            let _e130_ = arrayLength((&l4_taps.member));
            let _e132_ = arrayLength((&readout_params.member));
            let _e134_ = arrayLength((&dry_or_upstream_adj.member));
            let _e136_ = arrayLength((&primary_out.member));
            let _e138_ = arrayLength((&l4_adj_out.member));
            let _e140_ = arrayLength((&weight_grads.member));
            let _e142_ = (_e125_.x & 255u);
            let _e145_ = uniforms.member.member;
            let _e148_ = uniforms.member.member_1_;
            let _e151_ = uniforms.member.member_2_;
            let _e154_ = uniforms.member.member_3_;
            if (_e145_ == 0u) {
            } else {
                if (_e148_ == 0u) {
                } else {
                    if (_e151_ == 0u) {
                    } else {
                        if (_e154_ == 0u) {
                        } else {
                            let _e161_ = uniforms.member.member_4_;
                            if (_e161_ == 0u) {
                                let _e165_ = uniforms.member.member_7_;
                                let _e168_ = uniforms.member.member_6_;
                                let _e170_ = ((_e168_ & 1u) != 0u);
                                let _e175_ = uniforms.member.member_5_;
                                let _e176_ = (_e175_ == 3u);
                                let _e177_ = select(1u, 2u, _e176_);
                                let _e178_ = (_e175_ != 0u);
                                if (_e124_.z >= _e154_) {
                                } else {
                                    let _e183_ = (_e124_.x * 256u);
                                    if (_e183_ >= _e145_) {
                                    } else {
                                        let _e188_ = (((_e124_.z * select(2u, 1u, _e170_)) * _e165_) * _e148_);
                                        if (_e124_.y < _e151_) {
                                            let _e191_ = ((_e124_.z * _e151_) + _e124_.y);
                                            phi_12057_ = false;
                                            phi_261_ = 0u;
                                            loop {
                                                let _e193_ = phi_12057_;
                                                let _e195_ = phi_261_;
                                                let _e196_ = (_e195_ < 24u);
                                                if _e196_ {
                                                    let _e197_ = (_e183_ + _e142_);
                                                    if (_e197_ >= _e145_) {
                                                        phi_485_ = type_21_(0f, 0f);
                                                    } else {
                                                        let _e199_ = select(6u, 3u, _e170_);
                                                        let _e200_ = (_e195_ < 12u);
                                                        if _e200_ {
                                                            phi_285_ = _e195_;
                                                        } else {
                                                            phi_285_ = (_e195_ - 12u);
                                                        }
                                                        let _e203_ = phi_285_;
                                                        let _e205_ = (_e203_ >> bitcast<u32>(2i));
                                                        let _e206_ = (_e203_ & 3u);
                                                        if _e200_ {
                                                            let _e207_ = (_e197_ < _e177_);
                                                            if _e207_ {
                                                                phi_386_ = type_21_(0f, 0f);
                                                                phi_387_ = type_21_();
                                                            } else {
                                                                let _e211_ = (((_e191_ * _e145_) + (_e197_ - _e177_)) * _e199_);
                                                                let _e212_ = (_e211_ + _e205_);
                                                                let _e213_ = (_e212_ < _e128_);
                                                                if _e213_ {
                                                                    if _e213_ {
                                                                    } else {
                                                                        phi_12131_ = true;
                                                                        break;
                                                                    }
                                                                    let _e216_ = l2_taps.member[_e212_];
                                                                    phi_312_ = _e216_;
                                                                } else {
                                                                    phi_312_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e218_ = phi_312_;
                                                                let _e219_ = (_e206_ & 3u);
                                                                switch bitcast<i32>(_e219_) {
                                                                    case 0: {
                                                                        phi_323_ = _e218_.x;
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_323_ = _e218_.y;
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_323_ = _e218_.z;
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_323_ = _e218_.w;
                                                                        break;
                                                                    }
                                                                }
                                                                let _e226_ = phi_323_;
                                                                if _e170_ {
                                                                    phi_352_ = 0f;
                                                                } else {
                                                                    let _e228_ = ((_e211_ + 3u) + _e205_);
                                                                    let _e229_ = (_e228_ < _e128_);
                                                                    if _e229_ {
                                                                        if _e229_ {
                                                                        } else {
                                                                            phi_12131_ = true;
                                                                            break;
                                                                        }
                                                                        let _e232_ = l2_taps.member[_e228_];
                                                                        phi_340_ = _e232_;
                                                                    } else {
                                                                        phi_340_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e234_ = phi_340_;
                                                                    switch bitcast<i32>(_e219_) {
                                                                        case 0: {
                                                                            phi_351_ = _e234_.x;
                                                                            break;
                                                                        }
                                                                        case 1: {
                                                                            phi_351_ = _e234_.y;
                                                                            break;
                                                                        }
                                                                        case 2: {
                                                                            phi_351_ = _e234_.z;
                                                                            break;
                                                                        }
                                                                        default: {
                                                                            phi_351_ = _e234_.w;
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e241_ = phi_351_;
                                                                    phi_352_ = _e241_;
                                                                }
                                                                let _e243_ = phi_352_;
                                                                let _e244_ = bitcast<u32>(_e226_);
                                                                let _e245_ = (_e244_ & 2139095040u);
                                                                if (_e245_ == 2139095040u) {
                                                                    phi_363_ = true;
                                                                } else {
                                                                    phi_363_ = (_e245_ == 0u);
                                                                }
                                                                let _e249_ = phi_363_;
                                                                let _e252_ = bitcast<u32>(_e243_);
                                                                let _e253_ = (_e252_ & 2139095040u);
                                                                if (_e253_ == 2139095040u) {
                                                                    phi_379_ = true;
                                                                } else {
                                                                    phi_379_ = (_e253_ == 0u);
                                                                }
                                                                let _e257_ = phi_379_;
                                                                phi_386_ = type_21_();
                                                                phi_387_ = type_21_(bitcast<f32>(select(_e244_, 0u, _e249_)), bitcast<f32>(select(_e252_, 0u, _e257_)));
                                                            }
                                                            let _e262_ = phi_386_;
                                                            let _e264_ = phi_387_;
                                                            phi_478_ = _e262_;
                                                            phi_479_ = _e264_;
                                                            phi_480_ = select(true, false, _e207_);
                                                        } else {
                                                            let _e268_ = (((_e191_ * _e145_) + _e197_) * _e199_);
                                                            let _e269_ = (_e268_ + _e205_);
                                                            let _e270_ = (_e269_ < _e130_);
                                                            if _e270_ {
                                                                if _e270_ {
                                                                } else {
                                                                    phi_12131_ = true;
                                                                    break;
                                                                }
                                                                let _e273_ = l4_taps.member[_e269_];
                                                                phi_404_ = _e273_;
                                                            } else {
                                                                phi_404_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e275_ = phi_404_;
                                                            let _e276_ = (_e206_ & 3u);
                                                            switch bitcast<i32>(_e276_) {
                                                                case 0: {
                                                                    phi_415_ = _e275_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_415_ = _e275_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_415_ = _e275_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_415_ = _e275_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e283_ = phi_415_;
                                                            if _e170_ {
                                                                phi_444_ = 0f;
                                                            } else {
                                                                let _e285_ = ((_e268_ + 3u) + _e205_);
                                                                let _e286_ = (_e285_ < _e130_);
                                                                if _e286_ {
                                                                    if _e286_ {
                                                                    } else {
                                                                        phi_12131_ = true;
                                                                        break;
                                                                    }
                                                                    let _e289_ = l4_taps.member[_e285_];
                                                                    phi_432_ = _e289_;
                                                                } else {
                                                                    phi_432_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e291_ = phi_432_;
                                                                switch bitcast<i32>(_e276_) {
                                                                    case 0: {
                                                                        phi_443_ = _e291_.x;
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_443_ = _e291_.y;
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_443_ = _e291_.z;
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_443_ = _e291_.w;
                                                                        break;
                                                                    }
                                                                }
                                                                let _e298_ = phi_443_;
                                                                phi_444_ = _e298_;
                                                            }
                                                            let _e300_ = phi_444_;
                                                            let _e301_ = bitcast<u32>(_e283_);
                                                            let _e302_ = (_e301_ & 2139095040u);
                                                            if (_e302_ == 2139095040u) {
                                                                phi_455_ = true;
                                                            } else {
                                                                phi_455_ = (_e302_ == 0u);
                                                            }
                                                            let _e306_ = phi_455_;
                                                            let _e309_ = bitcast<u32>(_e300_);
                                                            let _e310_ = (_e309_ & 2139095040u);
                                                            if (_e310_ == 2139095040u) {
                                                                phi_471_ = true;
                                                            } else {
                                                                phi_471_ = (_e310_ == 0u);
                                                            }
                                                            let _e314_ = phi_471_;
                                                            phi_478_ = type_21_();
                                                            phi_479_ = type_21_(bitcast<f32>(select(_e301_, 0u, _e306_)), bitcast<f32>(select(_e309_, 0u, _e314_)));
                                                            phi_480_ = true;
                                                        }
                                                        let _e319_ = phi_478_;
                                                        let _e321_ = phi_479_;
                                                        let _e323_ = phi_480_;
                                                        if _e323_ {
                                                            phi_484_ = _e321_;
                                                        } else {
                                                            phi_484_ = _e319_;
                                                        }
                                                        let _e325_ = phi_484_;
                                                        phi_485_ = _e325_;
                                                    }
                                                    let _e327_ = phi_485_;
                                                    let _e330_ = (64u + _e142_);
                                                    let _e331_ = (_e330_ < 320u);
                                                    if _e331_ {
                                                    } else {
                                                        phi_12131_ = true;
                                                        break;
                                                    }
                                                    buf_l[_e330_] = _e327_.member;
                                                    if _e170_ {
                                                    } else {
                                                        if _e331_ {
                                                        } else {
                                                            phi_12131_ = true;
                                                            break;
                                                        }
                                                        buf_r[_e330_] = _e327_.member_1_;
                                                    }
                                                    if _e178_ {
                                                        if (_e142_ < 64u) {
                                                            if (_e197_ >= 64u) {
                                                                let _e336_ = (_e197_ - 64u);
                                                                if (_e336_ >= _e145_) {
                                                                    phi_733_ = type_21_(0f, 0f);
                                                                } else {
                                                                    let _e338_ = select(6u, 3u, _e170_);
                                                                    let _e339_ = (_e195_ < 12u);
                                                                    if _e339_ {
                                                                        phi_533_ = _e195_;
                                                                    } else {
                                                                        phi_533_ = (_e195_ - 12u);
                                                                    }
                                                                    let _e342_ = phi_533_;
                                                                    let _e344_ = (_e342_ >> bitcast<u32>(2i));
                                                                    let _e345_ = (_e342_ & 3u);
                                                                    if _e339_ {
                                                                        let _e346_ = (_e336_ < _e177_);
                                                                        if _e346_ {
                                                                            phi_634_ = type_21_(0f, 0f);
                                                                            phi_635_ = type_21_();
                                                                        } else {
                                                                            let _e350_ = (((_e191_ * _e145_) + (_e336_ - _e177_)) * _e338_);
                                                                            let _e351_ = (_e350_ + _e344_);
                                                                            let _e352_ = (_e351_ < _e128_);
                                                                            if _e352_ {
                                                                                if _e352_ {
                                                                                } else {
                                                                                    phi_12131_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e355_ = l2_taps.member[_e351_];
                                                                                phi_560_ = _e355_;
                                                                            } else {
                                                                                phi_560_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e357_ = phi_560_;
                                                                            let _e358_ = (_e345_ & 3u);
                                                                            switch bitcast<i32>(_e358_) {
                                                                                case 0: {
                                                                                    phi_571_ = _e357_.x;
                                                                                    break;
                                                                                }
                                                                                case 1: {
                                                                                    phi_571_ = _e357_.y;
                                                                                    break;
                                                                                }
                                                                                case 2: {
                                                                                    phi_571_ = _e357_.z;
                                                                                    break;
                                                                                }
                                                                                default: {
                                                                                    phi_571_ = _e357_.w;
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e365_ = phi_571_;
                                                                            if _e170_ {
                                                                                phi_600_ = 0f;
                                                                            } else {
                                                                                let _e367_ = ((_e350_ + 3u) + _e344_);
                                                                                let _e368_ = (_e367_ < _e128_);
                                                                                if _e368_ {
                                                                                    if _e368_ {
                                                                                    } else {
                                                                                        phi_12131_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e371_ = l2_taps.member[_e367_];
                                                                                    phi_588_ = _e371_;
                                                                                } else {
                                                                                    phi_588_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e373_ = phi_588_;
                                                                                switch bitcast<i32>(_e358_) {
                                                                                    case 0: {
                                                                                        phi_599_ = _e373_.x;
                                                                                        break;
                                                                                    }
                                                                                    case 1: {
                                                                                        phi_599_ = _e373_.y;
                                                                                        break;
                                                                                    }
                                                                                    case 2: {
                                                                                        phi_599_ = _e373_.z;
                                                                                        break;
                                                                                    }
                                                                                    default: {
                                                                                        phi_599_ = _e373_.w;
                                                                                        break;
                                                                                    }
                                                                                }
                                                                                let _e380_ = phi_599_;
                                                                                phi_600_ = _e380_;
                                                                            }
                                                                            let _e382_ = phi_600_;
                                                                            let _e383_ = bitcast<u32>(_e365_);
                                                                            let _e384_ = (_e383_ & 2139095040u);
                                                                            if (_e384_ == 2139095040u) {
                                                                                phi_611_ = true;
                                                                            } else {
                                                                                phi_611_ = (_e384_ == 0u);
                                                                            }
                                                                            let _e388_ = phi_611_;
                                                                            let _e391_ = bitcast<u32>(_e382_);
                                                                            let _e392_ = (_e391_ & 2139095040u);
                                                                            if (_e392_ == 2139095040u) {
                                                                                phi_627_ = true;
                                                                            } else {
                                                                                phi_627_ = (_e392_ == 0u);
                                                                            }
                                                                            let _e396_ = phi_627_;
                                                                            phi_634_ = type_21_();
                                                                            phi_635_ = type_21_(bitcast<f32>(select(_e383_, 0u, _e388_)), bitcast<f32>(select(_e391_, 0u, _e396_)));
                                                                        }
                                                                        let _e401_ = phi_634_;
                                                                        let _e403_ = phi_635_;
                                                                        phi_726_ = _e401_;
                                                                        phi_727_ = _e403_;
                                                                        phi_728_ = select(true, false, _e346_);
                                                                    } else {
                                                                        let _e407_ = (((_e191_ * _e145_) + _e336_) * _e338_);
                                                                        let _e408_ = (_e407_ + _e344_);
                                                                        let _e409_ = (_e408_ < _e130_);
                                                                        if _e409_ {
                                                                            if _e409_ {
                                                                            } else {
                                                                                phi_12131_ = true;
                                                                                break;
                                                                            }
                                                                            let _e412_ = l4_taps.member[_e408_];
                                                                            phi_652_ = _e412_;
                                                                        } else {
                                                                            phi_652_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e414_ = phi_652_;
                                                                        let _e415_ = (_e345_ & 3u);
                                                                        switch bitcast<i32>(_e415_) {
                                                                            case 0: {
                                                                                phi_663_ = _e414_.x;
                                                                                break;
                                                                            }
                                                                            case 1: {
                                                                                phi_663_ = _e414_.y;
                                                                                break;
                                                                            }
                                                                            case 2: {
                                                                                phi_663_ = _e414_.z;
                                                                                break;
                                                                            }
                                                                            default: {
                                                                                phi_663_ = _e414_.w;
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e422_ = phi_663_;
                                                                        if _e170_ {
                                                                            phi_692_ = 0f;
                                                                        } else {
                                                                            let _e424_ = ((_e407_ + 3u) + _e344_);
                                                                            let _e425_ = (_e424_ < _e130_);
                                                                            if _e425_ {
                                                                                if _e425_ {
                                                                                } else {
                                                                                    phi_12131_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e428_ = l4_taps.member[_e424_];
                                                                                phi_680_ = _e428_;
                                                                            } else {
                                                                                phi_680_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e430_ = phi_680_;
                                                                            switch bitcast<i32>(_e415_) {
                                                                                case 0: {
                                                                                    phi_691_ = _e430_.x;
                                                                                    break;
                                                                                }
                                                                                case 1: {
                                                                                    phi_691_ = _e430_.y;
                                                                                    break;
                                                                                }
                                                                                case 2: {
                                                                                    phi_691_ = _e430_.z;
                                                                                    break;
                                                                                }
                                                                                default: {
                                                                                    phi_691_ = _e430_.w;
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e437_ = phi_691_;
                                                                            phi_692_ = _e437_;
                                                                        }
                                                                        let _e439_ = phi_692_;
                                                                        let _e440_ = bitcast<u32>(_e422_);
                                                                        let _e441_ = (_e440_ & 2139095040u);
                                                                        if (_e441_ == 2139095040u) {
                                                                            phi_703_ = true;
                                                                        } else {
                                                                            phi_703_ = (_e441_ == 0u);
                                                                        }
                                                                        let _e445_ = phi_703_;
                                                                        let _e448_ = bitcast<u32>(_e439_);
                                                                        let _e449_ = (_e448_ & 2139095040u);
                                                                        if (_e449_ == 2139095040u) {
                                                                            phi_719_ = true;
                                                                        } else {
                                                                            phi_719_ = (_e449_ == 0u);
                                                                        }
                                                                        let _e453_ = phi_719_;
                                                                        phi_726_ = type_21_();
                                                                        phi_727_ = type_21_(bitcast<f32>(select(_e440_, 0u, _e445_)), bitcast<f32>(select(_e448_, 0u, _e453_)));
                                                                        phi_728_ = true;
                                                                    }
                                                                    let _e458_ = phi_726_;
                                                                    let _e460_ = phi_727_;
                                                                    let _e462_ = phi_728_;
                                                                    if _e462_ {
                                                                        phi_732_ = _e460_;
                                                                    } else {
                                                                        phi_732_ = _e458_;
                                                                    }
                                                                    let _e464_ = phi_732_;
                                                                    phi_733_ = _e464_;
                                                                }
                                                                let _e466_ = phi_733_;
                                                                phi_738_ = _e466_;
                                                            } else {
                                                                phi_738_ = type_21_(0f, 0f);
                                                            }
                                                            let _e468_ = phi_738_;
                                                            let _e471_ = (_e142_ < 320u);
                                                            if _e471_ {
                                                            } else {
                                                                phi_12131_ = true;
                                                                break;
                                                            }
                                                            buf_l[_e142_] = _e468_.member;
                                                            if _e170_ {
                                                            } else {
                                                                if _e471_ {
                                                                } else {
                                                                    phi_12131_ = true;
                                                                    break;
                                                                }
                                                                buf_r[_e142_] = _e468_.member_1_;
                                                            }
                                                        }
                                                    }
                                                    workgroupBarrier();
                                                    let _e475_ = ((_e124_.y * 24u) + _e195_);
                                                    if _e178_ {
                                                        if (_e142_ < 128u) {
                                                            let _e479_ = ((_e183_ >> bitcast<u32>(1i)) + _e142_);
                                                            if (_e479_ < _e148_) {
                                                                let _e482_ = (_e142_ << bitcast<u32>(1i));
                                                                let _e483_ = (64u + _e482_);
                                                                let _e484_ = (_e175_ == 1u);
                                                                if _e484_ {
                                                                    local_29_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                    let _e485_ = (_e482_ + 49u);
                                                                    if (_e485_ < 320u) {
                                                                    } else {
                                                                        phi_12131_ = true;
                                                                        break;
                                                                    }
                                                                    let _e488_ = buf_l[_e485_];
                                                                    let _e491_ = local_29_[0];
                                                                    if (_e483_ < 320u) {
                                                                    } else {
                                                                        phi_12131_ = true;
                                                                        break;
                                                                    }
                                                                    let _e494_ = buf_l[_e483_];
                                                                    let _e495_ = (_e482_ + 34u);
                                                                    if (_e495_ < 320u) {
                                                                    } else {
                                                                        phi_12131_ = true;
                                                                        break;
                                                                    }
                                                                    let _e498_ = buf_l[_e495_];
                                                                    phi_807_ = 1u;
                                                                    phi_810_ = ((0.5f * _e488_) + (_e491_ * (_e494_ + _e498_)));
                                                                    loop {
                                                                        let _e503_ = phi_807_;
                                                                        let _e505_ = phi_810_;
                                                                        local_32_ = _e505_;
                                                                        let _e506_ = (_e503_ < 8u);
                                                                        if _e506_ {
                                                                            if _e506_ {
                                                                            } else {
                                                                                phi_12107_ = true;
                                                                                break;
                                                                            }
                                                                            let _e508_ = local_29_[_e503_];
                                                                            let _e509_ = (2u * _e503_);
                                                                            let _e510_ = (_e483_ - _e509_);
                                                                            if (_e510_ < 320u) {
                                                                            } else {
                                                                                phi_12107_ = true;
                                                                                break;
                                                                            }
                                                                            let _e513_ = buf_l[_e510_];
                                                                            let _e515_ = (_e483_ - (30u - _e509_));
                                                                            if (_e515_ < 320u) {
                                                                            } else {
                                                                                phi_12107_ = true;
                                                                                break;
                                                                            }
                                                                            let _e518_ = buf_l[_e515_];
                                                                            phi_808_ = (_e503_ + 1u);
                                                                            phi_811_ = (_e505_ + (_e508_ * (_e513_ + _e518_)));
                                                                        } else {
                                                                            phi_808_ = u32();
                                                                            phi_811_ = f32();
                                                                        }
                                                                        let _e524_ = phi_808_;
                                                                        let _e526_ = phi_811_;
                                                                        phi_807_ = _e524_;
                                                                        phi_810_ = _e526_;
                                                                        phi_12107_ = _e193_;
                                                                        if !(_e506_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e529_ = phi_12107_;
                                                                    phi_12131_ = _e529_;
                                                                    if _e529_ {
                                                                        break;
                                                                    }
                                                                    let _e531_ = local_32_;
                                                                    let _e532_ = bitcast<u32>(_e531_);
                                                                    let _e533_ = (_e532_ & 2139095040u);
                                                                    if (_e533_ == 2139095040u) {
                                                                        phi_858_ = true;
                                                                    } else {
                                                                        phi_858_ = (_e533_ == 0u);
                                                                    }
                                                                    let _e537_ = phi_858_;
                                                                    phi_12114_ = _e529_;
                                                                    phi_1071_ = bitcast<f32>(select(_e532_, 0u, _e537_));
                                                                } else {
                                                                    if (_e175_ == 2u) {
                                                                        local_30_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                        let _e541_ = (_e482_ + 33u);
                                                                        if (_e541_ < 320u) {
                                                                        } else {
                                                                            phi_12131_ = true;
                                                                            break;
                                                                        }
                                                                        let _e544_ = buf_l[_e541_];
                                                                        let _e547_ = local_30_[0];
                                                                        if (_e483_ < 320u) {
                                                                        } else {
                                                                            phi_12131_ = true;
                                                                            break;
                                                                        }
                                                                        let _e550_ = buf_l[_e483_];
                                                                        let _e551_ = (_e482_ + 2u);
                                                                        if (_e551_ < 320u) {
                                                                        } else {
                                                                            phi_12131_ = true;
                                                                            break;
                                                                        }
                                                                        let _e554_ = buf_l[_e551_];
                                                                        phi_898_ = 1u;
                                                                        phi_901_ = ((0.5f * _e544_) + (_e547_ * (_e550_ + _e554_)));
                                                                        loop {
                                                                            let _e559_ = phi_898_;
                                                                            let _e561_ = phi_901_;
                                                                            local_33_ = _e561_;
                                                                            let _e562_ = (_e559_ < 16u);
                                                                            if _e562_ {
                                                                                if _e562_ {
                                                                                } else {
                                                                                    phi_12104_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e564_ = local_30_[_e559_];
                                                                                let _e565_ = (2u * _e559_);
                                                                                let _e566_ = (_e483_ - _e565_);
                                                                                if (_e566_ < 320u) {
                                                                                } else {
                                                                                    phi_12104_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e569_ = buf_l[_e566_];
                                                                                let _e571_ = (_e483_ - (62u - _e565_));
                                                                                if (_e571_ < 320u) {
                                                                                } else {
                                                                                    phi_12104_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e574_ = buf_l[_e571_];
                                                                                phi_899_ = (_e559_ + 1u);
                                                                                phi_902_ = (_e561_ + (_e564_ * (_e569_ + _e574_)));
                                                                            } else {
                                                                                phi_899_ = u32();
                                                                                phi_902_ = f32();
                                                                            }
                                                                            let _e580_ = phi_899_;
                                                                            let _e582_ = phi_902_;
                                                                            phi_898_ = _e580_;
                                                                            phi_901_ = _e582_;
                                                                            phi_12104_ = _e193_;
                                                                            if !(_e562_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e585_ = phi_12104_;
                                                                        phi_12131_ = _e585_;
                                                                        if _e585_ {
                                                                            break;
                                                                        }
                                                                        let _e587_ = local_33_;
                                                                        let _e588_ = bitcast<u32>(_e587_);
                                                                        let _e589_ = (_e588_ & 2139095040u);
                                                                        if (_e589_ == 2139095040u) {
                                                                            phi_949_ = true;
                                                                        } else {
                                                                            phi_949_ = (_e589_ == 0u);
                                                                        }
                                                                        let _e593_ = phi_949_;
                                                                        phi_12117_ = _e585_;
                                                                        phi_1070_ = bitcast<f32>(select(_e588_, 0u, _e593_));
                                                                    } else {
                                                                        if _e176_ {
                                                                            local_31_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                            let _e596_ = (_e482_ + 53u);
                                                                            if (_e596_ < 320u) {
                                                                            } else {
                                                                                phi_12131_ = true;
                                                                                break;
                                                                            }
                                                                            let _e599_ = buf_l[_e596_];
                                                                            let _e602_ = local_31_[0];
                                                                            if (_e483_ < 320u) {
                                                                            } else {
                                                                                phi_12131_ = true;
                                                                                break;
                                                                            }
                                                                            let _e605_ = buf_l[_e483_];
                                                                            let _e606_ = (_e482_ + 42u);
                                                                            if (_e606_ < 320u) {
                                                                            } else {
                                                                                phi_12131_ = true;
                                                                                break;
                                                                            }
                                                                            let _e609_ = buf_l[_e606_];
                                                                            phi_989_ = 1u;
                                                                            phi_992_ = ((0.5f * _e599_) + (_e602_ * (_e605_ + _e609_)));
                                                                            loop {
                                                                                let _e614_ = phi_989_;
                                                                                let _e616_ = phi_992_;
                                                                                local_34_ = _e616_;
                                                                                let _e617_ = (_e614_ < 6u);
                                                                                if _e617_ {
                                                                                    if _e617_ {
                                                                                    } else {
                                                                                        phi_12047_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e619_ = local_31_[_e614_];
                                                                                    let _e620_ = (2u * _e614_);
                                                                                    let _e621_ = (_e483_ - _e620_);
                                                                                    if (_e621_ < 320u) {
                                                                                    } else {
                                                                                        phi_12047_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e624_ = buf_l[_e621_];
                                                                                    let _e626_ = (_e483_ - (22u - _e620_));
                                                                                    if (_e626_ < 320u) {
                                                                                    } else {
                                                                                        phi_12047_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e629_ = buf_l[_e626_];
                                                                                    phi_990_ = (_e614_ + 1u);
                                                                                    phi_993_ = (_e616_ + (_e619_ * (_e624_ + _e629_)));
                                                                                } else {
                                                                                    phi_990_ = u32();
                                                                                    phi_993_ = f32();
                                                                                }
                                                                                let _e635_ = phi_990_;
                                                                                let _e637_ = phi_993_;
                                                                                phi_989_ = _e635_;
                                                                                phi_992_ = _e637_;
                                                                                phi_12047_ = _e193_;
                                                                                if !(_e617_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e640_ = phi_12047_;
                                                                            phi_12131_ = _e640_;
                                                                            if _e640_ {
                                                                                break;
                                                                            }
                                                                            let _e642_ = local_34_;
                                                                            let _e643_ = bitcast<u32>(_e642_);
                                                                            let _e644_ = (_e643_ & 2139095040u);
                                                                            if (_e644_ == 2139095040u) {
                                                                                phi_1040_ = true;
                                                                            } else {
                                                                                phi_1040_ = (_e644_ == 0u);
                                                                            }
                                                                            let _e648_ = phi_1040_;
                                                                            phi_12120_ = _e640_;
                                                                            phi_1069_ = bitcast<f32>(select(_e643_, 0u, _e648_));
                                                                        } else {
                                                                            if (_e483_ < 320u) {
                                                                            } else {
                                                                                phi_12131_ = true;
                                                                                break;
                                                                            }
                                                                            let _e653_ = buf_l[_e483_];
                                                                            let _e654_ = bitcast<u32>(_e653_);
                                                                            let _e655_ = (_e654_ & 2139095040u);
                                                                            if (_e655_ == 2139095040u) {
                                                                                phi_1063_ = true;
                                                                            } else {
                                                                                phi_1063_ = (_e655_ == 0u);
                                                                            }
                                                                            let _e659_ = phi_1063_;
                                                                            phi_12120_ = _e193_;
                                                                            phi_1069_ = bitcast<f32>(select(_e654_, 0u, _e659_));
                                                                        }
                                                                        let _e663_ = phi_12120_;
                                                                        let _e665_ = phi_1069_;
                                                                        phi_12117_ = _e663_;
                                                                        phi_1070_ = _e665_;
                                                                    }
                                                                    let _e667_ = phi_12117_;
                                                                    let _e669_ = phi_1070_;
                                                                    phi_12114_ = _e667_;
                                                                    phi_1071_ = _e669_;
                                                                }
                                                                let _e671_ = phi_12114_;
                                                                let _e673_ = phi_1071_;
                                                                let _e676_ = ((_e188_ + (_e475_ * _e148_)) + _e479_);
                                                                let _e677_ = (_e676_ < _e136_);
                                                                if _e677_ {
                                                                    if _e677_ {
                                                                    } else {
                                                                        phi_12131_ = true;
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e676_] = _e673_;
                                                                }
                                                                if _e170_ {
                                                                    phi_12136_ = _e671_;
                                                                } else {
                                                                    if _e484_ {
                                                                        local_26_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                        let _e680_ = (_e482_ + 49u);
                                                                        if (_e680_ < 320u) {
                                                                        } else {
                                                                            phi_12131_ = true;
                                                                            break;
                                                                        }
                                                                        let _e683_ = buf_r[_e680_];
                                                                        let _e686_ = local_26_[0];
                                                                        if (_e483_ < 320u) {
                                                                        } else {
                                                                            phi_12131_ = true;
                                                                            break;
                                                                        }
                                                                        let _e689_ = buf_r[_e483_];
                                                                        let _e690_ = (_e482_ + 34u);
                                                                        if (_e690_ < 320u) {
                                                                        } else {
                                                                            phi_12131_ = true;
                                                                            break;
                                                                        }
                                                                        let _e693_ = buf_r[_e690_];
                                                                        phi_1122_ = 1u;
                                                                        phi_1125_ = ((0.5f * _e683_) + (_e686_ * (_e689_ + _e693_)));
                                                                        loop {
                                                                            let _e698_ = phi_1122_;
                                                                            let _e700_ = phi_1125_;
                                                                            local_35_ = _e700_;
                                                                            let _e701_ = (_e698_ < 8u);
                                                                            if _e701_ {
                                                                                if _e701_ {
                                                                                } else {
                                                                                    phi_12128_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e703_ = local_26_[_e698_];
                                                                                let _e704_ = (2u * _e698_);
                                                                                let _e705_ = (_e483_ - _e704_);
                                                                                if (_e705_ < 320u) {
                                                                                } else {
                                                                                    phi_12128_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e708_ = buf_r[_e705_];
                                                                                let _e710_ = (_e483_ - (30u - _e704_));
                                                                                if (_e710_ < 320u) {
                                                                                } else {
                                                                                    phi_12128_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e713_ = buf_r[_e710_];
                                                                                phi_1123_ = (_e698_ + 1u);
                                                                                phi_1126_ = (_e700_ + (_e703_ * (_e708_ + _e713_)));
                                                                            } else {
                                                                                phi_1123_ = u32();
                                                                                phi_1126_ = f32();
                                                                            }
                                                                            let _e719_ = phi_1123_;
                                                                            let _e721_ = phi_1126_;
                                                                            phi_1122_ = _e719_;
                                                                            phi_1125_ = _e721_;
                                                                            phi_12128_ = _e671_;
                                                                            if !(_e701_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e724_ = phi_12128_;
                                                                        phi_12131_ = _e724_;
                                                                        if _e724_ {
                                                                            break;
                                                                        }
                                                                        let _e726_ = local_35_;
                                                                        let _e727_ = bitcast<u32>(_e726_);
                                                                        let _e728_ = (_e727_ & 2139095040u);
                                                                        if (_e728_ == 2139095040u) {
                                                                            phi_1173_ = true;
                                                                        } else {
                                                                            phi_1173_ = (_e728_ == 0u);
                                                                        }
                                                                        let _e732_ = phi_1173_;
                                                                        phi_12138_ = _e724_;
                                                                        phi_1386_ = bitcast<f32>(select(_e727_, 0u, _e732_));
                                                                    } else {
                                                                        if (_e175_ == 2u) {
                                                                            local_27_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                            let _e736_ = (_e482_ + 33u);
                                                                            if (_e736_ < 320u) {
                                                                            } else {
                                                                                phi_12131_ = true;
                                                                                break;
                                                                            }
                                                                            let _e739_ = buf_r[_e736_];
                                                                            let _e742_ = local_27_[0];
                                                                            if (_e483_ < 320u) {
                                                                            } else {
                                                                                phi_12131_ = true;
                                                                                break;
                                                                            }
                                                                            let _e745_ = buf_r[_e483_];
                                                                            let _e746_ = (_e482_ + 2u);
                                                                            if (_e746_ < 320u) {
                                                                            } else {
                                                                                phi_12131_ = true;
                                                                                break;
                                                                            }
                                                                            let _e749_ = buf_r[_e746_];
                                                                            phi_1213_ = 1u;
                                                                            phi_1216_ = ((0.5f * _e739_) + (_e742_ * (_e745_ + _e749_)));
                                                                            loop {
                                                                                let _e754_ = phi_1213_;
                                                                                let _e756_ = phi_1216_;
                                                                                local_36_ = _e756_;
                                                                                let _e757_ = (_e754_ < 16u);
                                                                                if _e757_ {
                                                                                    if _e757_ {
                                                                                    } else {
                                                                                        phi_12125_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e759_ = local_27_[_e754_];
                                                                                    let _e760_ = (2u * _e754_);
                                                                                    let _e761_ = (_e483_ - _e760_);
                                                                                    if (_e761_ < 320u) {
                                                                                    } else {
                                                                                        phi_12125_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e764_ = buf_r[_e761_];
                                                                                    let _e766_ = (_e483_ - (62u - _e760_));
                                                                                    if (_e766_ < 320u) {
                                                                                    } else {
                                                                                        phi_12125_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e769_ = buf_r[_e766_];
                                                                                    phi_1214_ = (_e754_ + 1u);
                                                                                    phi_1217_ = (_e756_ + (_e759_ * (_e764_ + _e769_)));
                                                                                } else {
                                                                                    phi_1214_ = u32();
                                                                                    phi_1217_ = f32();
                                                                                }
                                                                                let _e775_ = phi_1214_;
                                                                                let _e777_ = phi_1217_;
                                                                                phi_1213_ = _e775_;
                                                                                phi_1216_ = _e777_;
                                                                                phi_12125_ = _e671_;
                                                                                if !(_e757_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e780_ = phi_12125_;
                                                                            phi_12131_ = _e780_;
                                                                            if _e780_ {
                                                                                break;
                                                                            }
                                                                            let _e782_ = local_36_;
                                                                            let _e783_ = bitcast<u32>(_e782_);
                                                                            let _e784_ = (_e783_ & 2139095040u);
                                                                            if (_e784_ == 2139095040u) {
                                                                                phi_1264_ = true;
                                                                            } else {
                                                                                phi_1264_ = (_e784_ == 0u);
                                                                            }
                                                                            let _e788_ = phi_1264_;
                                                                            phi_12141_ = _e780_;
                                                                            phi_1385_ = bitcast<f32>(select(_e783_, 0u, _e788_));
                                                                        } else {
                                                                            if _e176_ {
                                                                                local_28_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                                let _e791_ = (_e482_ + 53u);
                                                                                if (_e791_ < 320u) {
                                                                                } else {
                                                                                    phi_12131_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e794_ = buf_r[_e791_];
                                                                                let _e797_ = local_28_[0];
                                                                                if (_e483_ < 320u) {
                                                                                } else {
                                                                                    phi_12131_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e800_ = buf_r[_e483_];
                                                                                let _e801_ = (_e482_ + 42u);
                                                                                if (_e801_ < 320u) {
                                                                                } else {
                                                                                    phi_12131_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e804_ = buf_r[_e801_];
                                                                                phi_1304_ = 1u;
                                                                                phi_1307_ = ((0.5f * _e794_) + (_e797_ * (_e800_ + _e804_)));
                                                                                loop {
                                                                                    let _e809_ = phi_1304_;
                                                                                    let _e811_ = phi_1307_;
                                                                                    local_37_ = _e811_;
                                                                                    let _e812_ = (_e809_ < 6u);
                                                                                    if _e812_ {
                                                                                        if _e812_ {
                                                                                        } else {
                                                                                            phi_12110_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e814_ = local_28_[_e809_];
                                                                                        let _e815_ = (2u * _e809_);
                                                                                        let _e816_ = (_e483_ - _e815_);
                                                                                        if (_e816_ < 320u) {
                                                                                        } else {
                                                                                            phi_12110_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e819_ = buf_r[_e816_];
                                                                                        let _e821_ = (_e483_ - (22u - _e815_));
                                                                                        if (_e821_ < 320u) {
                                                                                        } else {
                                                                                            phi_12110_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e824_ = buf_r[_e821_];
                                                                                        phi_1305_ = (_e809_ + 1u);
                                                                                        phi_1308_ = (_e811_ + (_e814_ * (_e819_ + _e824_)));
                                                                                    } else {
                                                                                        phi_1305_ = u32();
                                                                                        phi_1308_ = f32();
                                                                                    }
                                                                                    let _e830_ = phi_1305_;
                                                                                    let _e832_ = phi_1308_;
                                                                                    phi_1304_ = _e830_;
                                                                                    phi_1307_ = _e832_;
                                                                                    phi_12110_ = _e671_;
                                                                                    if !(_e812_) {
                                                                                        break;
                                                                                    }
                                                                                }
                                                                                let _e835_ = phi_12110_;
                                                                                phi_12131_ = _e835_;
                                                                                if _e835_ {
                                                                                    break;
                                                                                }
                                                                                let _e837_ = local_37_;
                                                                                let _e838_ = bitcast<u32>(_e837_);
                                                                                let _e839_ = (_e838_ & 2139095040u);
                                                                                if (_e839_ == 2139095040u) {
                                                                                    phi_1355_ = true;
                                                                                } else {
                                                                                    phi_1355_ = (_e839_ == 0u);
                                                                                }
                                                                                let _e843_ = phi_1355_;
                                                                                phi_12144_ = _e835_;
                                                                                phi_1384_ = bitcast<f32>(select(_e838_, 0u, _e843_));
                                                                            } else {
                                                                                if (_e483_ < 320u) {
                                                                                } else {
                                                                                    phi_12131_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e848_ = buf_r[_e483_];
                                                                                let _e849_ = bitcast<u32>(_e848_);
                                                                                let _e850_ = (_e849_ & 2139095040u);
                                                                                if (_e850_ == 2139095040u) {
                                                                                    phi_1378_ = true;
                                                                                } else {
                                                                                    phi_1378_ = (_e850_ == 0u);
                                                                                }
                                                                                let _e854_ = phi_1378_;
                                                                                phi_12144_ = _e671_;
                                                                                phi_1384_ = bitcast<f32>(select(_e849_, 0u, _e854_));
                                                                            }
                                                                            let _e858_ = phi_12144_;
                                                                            let _e860_ = phi_1384_;
                                                                            phi_12141_ = _e858_;
                                                                            phi_1385_ = _e860_;
                                                                        }
                                                                        let _e862_ = phi_12141_;
                                                                        let _e864_ = phi_1385_;
                                                                        phi_12138_ = _e862_;
                                                                        phi_1386_ = _e864_;
                                                                    }
                                                                    let _e866_ = phi_12138_;
                                                                    let _e868_ = phi_1386_;
                                                                    let _e872_ = ((_e188_ + ((_e165_ + _e475_) * _e148_)) + _e479_);
                                                                    let _e873_ = (_e872_ < _e136_);
                                                                    if _e873_ {
                                                                        if _e873_ {
                                                                        } else {
                                                                            phi_12131_ = true;
                                                                            break;
                                                                        }
                                                                        primary_out.member[_e872_] = _e868_;
                                                                    }
                                                                    phi_12136_ = _e866_;
                                                                }
                                                                let _e877_ = phi_12136_;
                                                                phi_12135_ = _e877_;
                                                            } else {
                                                                phi_12135_ = _e193_;
                                                            }
                                                            let _e879_ = phi_12135_;
                                                            phi_12134_ = _e879_;
                                                        } else {
                                                            phi_12134_ = _e193_;
                                                        }
                                                        let _e881_ = phi_12134_;
                                                        phi_12133_ = _e881_;
                                                    } else {
                                                        if (_e197_ < _e148_) {
                                                            let _e885_ = ((_e188_ + (_e475_ * _e148_)) + _e197_);
                                                            if _e331_ {
                                                            } else {
                                                                phi_12131_ = true;
                                                                break;
                                                            }
                                                            let _e886_ = buf_l[_e330_];
                                                            let _e887_ = (_e885_ < _e136_);
                                                            if _e887_ {
                                                                if _e887_ {
                                                                } else {
                                                                    phi_12131_ = true;
                                                                    break;
                                                                }
                                                                primary_out.member[_e885_] = _e886_;
                                                            }
                                                            if _e170_ {
                                                            } else {
                                                                let _e893_ = ((_e188_ + ((_e165_ + _e475_) * _e148_)) + _e197_);
                                                                if _e331_ {
                                                                } else {
                                                                    phi_12131_ = true;
                                                                    break;
                                                                }
                                                                let _e895_ = buf_r[_e330_];
                                                                let _e896_ = (_e893_ < _e136_);
                                                                if _e896_ {
                                                                    if _e896_ {
                                                                    } else {
                                                                        phi_12131_ = true;
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e893_] = _e895_;
                                                                }
                                                            }
                                                        }
                                                        phi_12133_ = _e193_;
                                                    }
                                                    let _e900_ = phi_12133_;
                                                    workgroupBarrier();
                                                    phi_12132_ = _e900_;
                                                    phi_262_ = (_e195_ + 1u);
                                                } else {
                                                    phi_12132_ = _e193_;
                                                    phi_262_ = u32();
                                                }
                                                let _e903_ = phi_12132_;
                                                let _e905_ = phi_262_;
                                                phi_12057_ = _e903_;
                                                phi_261_ = _e905_;
                                                phi_12131_ = _e903_;
                                                if !(_e196_) {
                                                    break;
                                                }
                                            }
                                            let _e908_ = phi_12131_;
                                            if _e908_ {
                                                break;
                                            }
                                        } else {
                                            if ((_e168_ & 2u) != 0u) {
                                                if (_e124_.y == _e151_) {
                                                    let _e910_ = (_e151_ * 24u);
                                                    let _e911_ = (_e183_ + _e142_);
                                                    if (_e911_ < _e145_) {
                                                        let _e914_ = ((_e124_.z * _e145_) + _e911_);
                                                        let _e915_ = (_e914_ < _e134_);
                                                        if _e915_ {
                                                            if _e915_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e918_ = dry_or_upstream_adj.member[_e914_];
                                                            phi_1479_ = _e918_;
                                                        } else {
                                                            phi_1479_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e920_ = phi_1479_;
                                                        phi_1480_ = _e920_;
                                                    } else {
                                                        phi_1480_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e922_ = phi_1480_;
                                                    let _e924_ = bitcast<u32>(_e922_.x);
                                                    let _e925_ = (_e924_ & 2139095040u);
                                                    if (_e925_ == 2139095040u) {
                                                        phi_1492_ = true;
                                                    } else {
                                                        phi_1492_ = (_e925_ == 0u);
                                                    }
                                                    let _e929_ = phi_1492_;
                                                    let _e932_ = (64u + _e142_);
                                                    let _e933_ = (_e932_ < 320u);
                                                    if _e933_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e932_] = bitcast<f32>(select(_e924_, 0u, _e929_));
                                                    if _e170_ {
                                                        phi_1525_ = 0f;
                                                    } else {
                                                        let _e936_ = bitcast<u32>(_e922_.y);
                                                        let _e937_ = (_e936_ & 2139095040u);
                                                        if (_e937_ == 2139095040u) {
                                                            phi_1519_ = true;
                                                        } else {
                                                            phi_1519_ = (_e937_ == 0u);
                                                        }
                                                        let _e941_ = phi_1519_;
                                                        phi_1525_ = bitcast<f32>(select(_e936_, 0u, _e941_));
                                                    }
                                                    let _e945_ = phi_1525_;
                                                    if _e933_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e932_] = _e945_;
                                                    if _e178_ {
                                                        if (_e142_ < 64u) {
                                                            if (_e911_ >= 64u) {
                                                                let _e949_ = (_e911_ - 64u);
                                                                if (_e949_ < _e145_) {
                                                                    let _e952_ = ((_e124_.z * _e145_) + _e949_);
                                                                    let _e953_ = (_e952_ < _e134_);
                                                                    if _e953_ {
                                                                        if _e953_ {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e956_ = dry_or_upstream_adj.member[_e952_];
                                                                        phi_1564_ = _e956_;
                                                                    } else {
                                                                        phi_1564_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e958_ = phi_1564_;
                                                                    phi_1565_ = _e958_;
                                                                } else {
                                                                    phi_1565_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e960_ = phi_1565_;
                                                                phi_1566_ = _e960_;
                                                            } else {
                                                                phi_1566_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e962_ = phi_1566_;
                                                            let _e964_ = bitcast<u32>(_e962_.x);
                                                            let _e965_ = (_e964_ & 2139095040u);
                                                            if (_e965_ == 2139095040u) {
                                                                phi_1578_ = true;
                                                            } else {
                                                                phi_1578_ = (_e965_ == 0u);
                                                            }
                                                            let _e969_ = phi_1578_;
                                                            let _e972_ = (_e142_ < 320u);
                                                            if _e972_ {
                                                            } else {
                                                                break;
                                                            }
                                                            buf_l[_e142_] = bitcast<f32>(select(_e964_, 0u, _e969_));
                                                            if _e170_ {
                                                                phi_1610_ = 0f;
                                                            } else {
                                                                let _e975_ = bitcast<u32>(_e962_.y);
                                                                let _e976_ = (_e975_ & 2139095040u);
                                                                if (_e976_ == 2139095040u) {
                                                                    phi_1604_ = true;
                                                                } else {
                                                                    phi_1604_ = (_e976_ == 0u);
                                                                }
                                                                let _e980_ = phi_1604_;
                                                                phi_1610_ = bitcast<f32>(select(_e975_, 0u, _e980_));
                                                            }
                                                            let _e984_ = phi_1610_;
                                                            if _e972_ {
                                                            } else {
                                                                break;
                                                            }
                                                            buf_r[_e142_] = _e984_;
                                                        }
                                                    }
                                                    workgroupBarrier();
                                                    if _e178_ {
                                                        if (_e142_ < 128u) {
                                                            let _e989_ = ((_e183_ >> bitcast<u32>(1i)) + _e142_);
                                                            if (_e989_ < _e148_) {
                                                                let _e992_ = (_e142_ << bitcast<u32>(1i));
                                                                let _e993_ = (64u + _e992_);
                                                                let _e994_ = (_e175_ == 1u);
                                                                if _e994_ {
                                                                    local_23_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                    let _e995_ = (_e992_ + 49u);
                                                                    if (_e995_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e998_ = buf_l[_e995_];
                                                                    let _e1001_ = local_23_[0];
                                                                    if (_e993_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e1004_ = buf_l[_e993_];
                                                                    let _e1005_ = (_e992_ + 34u);
                                                                    if (_e1005_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e1008_ = buf_l[_e1005_];
                                                                    phi_1666_ = 1u;
                                                                    phi_1669_ = ((0.5f * _e998_) + (_e1001_ * (_e1004_ + _e1008_)));
                                                                    loop {
                                                                        let _e1013_ = phi_1666_;
                                                                        let _e1015_ = phi_1669_;
                                                                        local_38_ = _e1015_;
                                                                        let _e1016_ = (_e1013_ < 8u);
                                                                        if _e1016_ {
                                                                            if _e1016_ {
                                                                            } else {
                                                                                phi_12024_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1018_ = local_23_[_e1013_];
                                                                            let _e1019_ = (2u * _e1013_);
                                                                            let _e1020_ = (_e993_ - _e1019_);
                                                                            if (_e1020_ < 320u) {
                                                                            } else {
                                                                                phi_12024_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1023_ = buf_l[_e1020_];
                                                                            let _e1025_ = (_e993_ - (30u - _e1019_));
                                                                            if (_e1025_ < 320u) {
                                                                            } else {
                                                                                phi_12024_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1028_ = buf_l[_e1025_];
                                                                            phi_1667_ = (_e1013_ + 1u);
                                                                            phi_1670_ = (_e1015_ + (_e1018_ * (_e1023_ + _e1028_)));
                                                                        } else {
                                                                            phi_1667_ = u32();
                                                                            phi_1670_ = f32();
                                                                        }
                                                                        let _e1034_ = phi_1667_;
                                                                        let _e1036_ = phi_1670_;
                                                                        phi_1666_ = _e1034_;
                                                                        phi_1669_ = _e1036_;
                                                                        phi_12024_ = false;
                                                                        if !(_e1016_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e1039_ = phi_12024_;
                                                                    if _e1039_ {
                                                                        break;
                                                                    }
                                                                    let _e1041_ = local_38_;
                                                                    let _e1042_ = bitcast<u32>(_e1041_);
                                                                    let _e1043_ = (_e1042_ & 2139095040u);
                                                                    if (_e1043_ == 2139095040u) {
                                                                        phi_1717_ = true;
                                                                    } else {
                                                                        phi_1717_ = (_e1043_ == 0u);
                                                                    }
                                                                    let _e1047_ = phi_1717_;
                                                                    phi_12030_ = _e1039_;
                                                                    phi_1930_ = bitcast<f32>(select(_e1042_, 0u, _e1047_));
                                                                } else {
                                                                    if (_e175_ == 2u) {
                                                                        local_24_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                        let _e1051_ = (_e992_ + 33u);
                                                                        if (_e1051_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1054_ = buf_l[_e1051_];
                                                                        let _e1057_ = local_24_[0];
                                                                        if (_e993_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1060_ = buf_l[_e993_];
                                                                        let _e1061_ = (_e992_ + 2u);
                                                                        if (_e1061_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1064_ = buf_l[_e1061_];
                                                                        phi_1757_ = 1u;
                                                                        phi_1760_ = ((0.5f * _e1054_) + (_e1057_ * (_e1060_ + _e1064_)));
                                                                        loop {
                                                                            let _e1069_ = phi_1757_;
                                                                            let _e1071_ = phi_1760_;
                                                                            local_39_ = _e1071_;
                                                                            let _e1072_ = (_e1069_ < 16u);
                                                                            if _e1072_ {
                                                                                if _e1072_ {
                                                                                } else {
                                                                                    phi_12021_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1074_ = local_24_[_e1069_];
                                                                                let _e1075_ = (2u * _e1069_);
                                                                                let _e1076_ = (_e993_ - _e1075_);
                                                                                if (_e1076_ < 320u) {
                                                                                } else {
                                                                                    phi_12021_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1079_ = buf_l[_e1076_];
                                                                                let _e1081_ = (_e993_ - (62u - _e1075_));
                                                                                if (_e1081_ < 320u) {
                                                                                } else {
                                                                                    phi_12021_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1084_ = buf_l[_e1081_];
                                                                                phi_1758_ = (_e1069_ + 1u);
                                                                                phi_1761_ = (_e1071_ + (_e1074_ * (_e1079_ + _e1084_)));
                                                                            } else {
                                                                                phi_1758_ = u32();
                                                                                phi_1761_ = f32();
                                                                            }
                                                                            let _e1090_ = phi_1758_;
                                                                            let _e1092_ = phi_1761_;
                                                                            phi_1757_ = _e1090_;
                                                                            phi_1760_ = _e1092_;
                                                                            phi_12021_ = false;
                                                                            if !(_e1072_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e1095_ = phi_12021_;
                                                                        if _e1095_ {
                                                                            break;
                                                                        }
                                                                        let _e1097_ = local_39_;
                                                                        let _e1098_ = bitcast<u32>(_e1097_);
                                                                        let _e1099_ = (_e1098_ & 2139095040u);
                                                                        if (_e1099_ == 2139095040u) {
                                                                            phi_1808_ = true;
                                                                        } else {
                                                                            phi_1808_ = (_e1099_ == 0u);
                                                                        }
                                                                        let _e1103_ = phi_1808_;
                                                                        phi_12033_ = _e1095_;
                                                                        phi_1929_ = bitcast<f32>(select(_e1098_, 0u, _e1103_));
                                                                    } else {
                                                                        if _e176_ {
                                                                            local_25_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                            let _e1106_ = (_e992_ + 53u);
                                                                            if (_e1106_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e1109_ = buf_l[_e1106_];
                                                                            let _e1112_ = local_25_[0];
                                                                            if (_e993_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e1115_ = buf_l[_e993_];
                                                                            let _e1116_ = (_e992_ + 42u);
                                                                            if (_e1116_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e1119_ = buf_l[_e1116_];
                                                                            phi_1848_ = 1u;
                                                                            phi_1851_ = ((0.5f * _e1109_) + (_e1112_ * (_e1115_ + _e1119_)));
                                                                            loop {
                                                                                let _e1124_ = phi_1848_;
                                                                                let _e1126_ = phi_1851_;
                                                                                local_40_ = _e1126_;
                                                                                let _e1127_ = (_e1124_ < 6u);
                                                                                if _e1127_ {
                                                                                    if _e1127_ {
                                                                                    } else {
                                                                                        phi_11999_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1129_ = local_25_[_e1124_];
                                                                                    let _e1130_ = (2u * _e1124_);
                                                                                    let _e1131_ = (_e993_ - _e1130_);
                                                                                    if (_e1131_ < 320u) {
                                                                                    } else {
                                                                                        phi_11999_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1134_ = buf_l[_e1131_];
                                                                                    let _e1136_ = (_e993_ - (22u - _e1130_));
                                                                                    if (_e1136_ < 320u) {
                                                                                    } else {
                                                                                        phi_11999_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1139_ = buf_l[_e1136_];
                                                                                    phi_1849_ = (_e1124_ + 1u);
                                                                                    phi_1852_ = (_e1126_ + (_e1129_ * (_e1134_ + _e1139_)));
                                                                                } else {
                                                                                    phi_1849_ = u32();
                                                                                    phi_1852_ = f32();
                                                                                }
                                                                                let _e1145_ = phi_1849_;
                                                                                let _e1147_ = phi_1852_;
                                                                                phi_1848_ = _e1145_;
                                                                                phi_1851_ = _e1147_;
                                                                                phi_11999_ = false;
                                                                                if !(_e1127_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e1150_ = phi_11999_;
                                                                            if _e1150_ {
                                                                                break;
                                                                            }
                                                                            let _e1152_ = local_40_;
                                                                            let _e1153_ = bitcast<u32>(_e1152_);
                                                                            let _e1154_ = (_e1153_ & 2139095040u);
                                                                            if (_e1154_ == 2139095040u) {
                                                                                phi_1899_ = true;
                                                                            } else {
                                                                                phi_1899_ = (_e1154_ == 0u);
                                                                            }
                                                                            let _e1158_ = phi_1899_;
                                                                            phi_12036_ = _e1150_;
                                                                            phi_1928_ = bitcast<f32>(select(_e1153_, 0u, _e1158_));
                                                                        } else {
                                                                            if (_e993_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e1163_ = buf_l[_e993_];
                                                                            let _e1164_ = bitcast<u32>(_e1163_);
                                                                            let _e1165_ = (_e1164_ & 2139095040u);
                                                                            if (_e1165_ == 2139095040u) {
                                                                                phi_1922_ = true;
                                                                            } else {
                                                                                phi_1922_ = (_e1165_ == 0u);
                                                                            }
                                                                            let _e1169_ = phi_1922_;
                                                                            phi_12036_ = false;
                                                                            phi_1928_ = bitcast<f32>(select(_e1164_, 0u, _e1169_));
                                                                        }
                                                                        let _e1173_ = phi_12036_;
                                                                        let _e1175_ = phi_1928_;
                                                                        phi_12033_ = _e1173_;
                                                                        phi_1929_ = _e1175_;
                                                                    }
                                                                    let _e1177_ = phi_12033_;
                                                                    let _e1179_ = phi_1929_;
                                                                    phi_12030_ = _e1177_;
                                                                    phi_1930_ = _e1179_;
                                                                }
                                                                let _e1181_ = phi_12030_;
                                                                let _e1183_ = phi_1930_;
                                                                if _e170_ {
                                                                    phi_2233_ = 0f;
                                                                } else {
                                                                    if _e994_ {
                                                                        local_20_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                        let _e1184_ = (_e992_ + 49u);
                                                                        if (_e1184_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1187_ = buf_r[_e1184_];
                                                                        let _e1190_ = local_20_[0];
                                                                        if (_e993_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1193_ = buf_r[_e993_];
                                                                        let _e1194_ = (_e992_ + 34u);
                                                                        if (_e1194_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1197_ = buf_r[_e1194_];
                                                                        phi_1968_ = 1u;
                                                                        phi_1971_ = ((0.5f * _e1187_) + (_e1190_ * (_e1193_ + _e1197_)));
                                                                        loop {
                                                                            let _e1202_ = phi_1968_;
                                                                            let _e1204_ = phi_1971_;
                                                                            local_41_ = _e1204_;
                                                                            let _e1205_ = (_e1202_ < 8u);
                                                                            if _e1205_ {
                                                                                if _e1205_ {
                                                                                } else {
                                                                                    phi_12044_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1207_ = local_20_[_e1202_];
                                                                                let _e1208_ = (2u * _e1202_);
                                                                                let _e1209_ = (_e993_ - _e1208_);
                                                                                if (_e1209_ < 320u) {
                                                                                } else {
                                                                                    phi_12044_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1212_ = buf_r[_e1209_];
                                                                                let _e1214_ = (_e993_ - (30u - _e1208_));
                                                                                if (_e1214_ < 320u) {
                                                                                } else {
                                                                                    phi_12044_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1217_ = buf_r[_e1214_];
                                                                                phi_1969_ = (_e1202_ + 1u);
                                                                                phi_1972_ = (_e1204_ + (_e1207_ * (_e1212_ + _e1217_)));
                                                                            } else {
                                                                                phi_1969_ = u32();
                                                                                phi_1972_ = f32();
                                                                            }
                                                                            let _e1223_ = phi_1969_;
                                                                            let _e1225_ = phi_1972_;
                                                                            phi_1968_ = _e1223_;
                                                                            phi_1971_ = _e1225_;
                                                                            phi_12044_ = _e1181_;
                                                                            if !(_e1205_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e1228_ = phi_12044_;
                                                                        if _e1228_ {
                                                                            break;
                                                                        }
                                                                        let _e1230_ = local_41_;
                                                                        let _e1231_ = bitcast<u32>(_e1230_);
                                                                        let _e1232_ = (_e1231_ & 2139095040u);
                                                                        if (_e1232_ == 2139095040u) {
                                                                            phi_2019_ = true;
                                                                        } else {
                                                                            phi_2019_ = (_e1232_ == 0u);
                                                                        }
                                                                        let _e1236_ = phi_2019_;
                                                                        phi_2232_ = bitcast<f32>(select(_e1231_, 0u, _e1236_));
                                                                    } else {
                                                                        if (_e175_ == 2u) {
                                                                            local_21_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                            let _e1240_ = (_e992_ + 33u);
                                                                            if (_e1240_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e1243_ = buf_r[_e1240_];
                                                                            let _e1246_ = local_21_[0];
                                                                            if (_e993_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e1249_ = buf_r[_e993_];
                                                                            let _e1250_ = (_e992_ + 2u);
                                                                            if (_e1250_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e1253_ = buf_r[_e1250_];
                                                                            phi_2059_ = 1u;
                                                                            phi_2062_ = ((0.5f * _e1243_) + (_e1246_ * (_e1249_ + _e1253_)));
                                                                            loop {
                                                                                let _e1258_ = phi_2059_;
                                                                                let _e1260_ = phi_2062_;
                                                                                local_42_ = _e1260_;
                                                                                let _e1261_ = (_e1258_ < 16u);
                                                                                if _e1261_ {
                                                                                    if _e1261_ {
                                                                                    } else {
                                                                                        phi_12041_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1263_ = local_21_[_e1258_];
                                                                                    let _e1264_ = (2u * _e1258_);
                                                                                    let _e1265_ = (_e993_ - _e1264_);
                                                                                    if (_e1265_ < 320u) {
                                                                                    } else {
                                                                                        phi_12041_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1268_ = buf_r[_e1265_];
                                                                                    let _e1270_ = (_e993_ - (62u - _e1264_));
                                                                                    if (_e1270_ < 320u) {
                                                                                    } else {
                                                                                        phi_12041_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1273_ = buf_r[_e1270_];
                                                                                    phi_2060_ = (_e1258_ + 1u);
                                                                                    phi_2063_ = (_e1260_ + (_e1263_ * (_e1268_ + _e1273_)));
                                                                                } else {
                                                                                    phi_2060_ = u32();
                                                                                    phi_2063_ = f32();
                                                                                }
                                                                                let _e1279_ = phi_2060_;
                                                                                let _e1281_ = phi_2063_;
                                                                                phi_2059_ = _e1279_;
                                                                                phi_2062_ = _e1281_;
                                                                                phi_12041_ = _e1181_;
                                                                                if !(_e1261_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e1284_ = phi_12041_;
                                                                            if _e1284_ {
                                                                                break;
                                                                            }
                                                                            let _e1286_ = local_42_;
                                                                            let _e1287_ = bitcast<u32>(_e1286_);
                                                                            let _e1288_ = (_e1287_ & 2139095040u);
                                                                            if (_e1288_ == 2139095040u) {
                                                                                phi_2110_ = true;
                                                                            } else {
                                                                                phi_2110_ = (_e1288_ == 0u);
                                                                            }
                                                                            let _e1292_ = phi_2110_;
                                                                            phi_2231_ = bitcast<f32>(select(_e1287_, 0u, _e1292_));
                                                                        } else {
                                                                            if _e176_ {
                                                                                local_22_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                                let _e1295_ = (_e992_ + 53u);
                                                                                if (_e1295_ < 320u) {
                                                                                } else {
                                                                                    break;
                                                                                }
                                                                                let _e1298_ = buf_r[_e1295_];
                                                                                let _e1301_ = local_22_[0];
                                                                                if (_e993_ < 320u) {
                                                                                } else {
                                                                                    break;
                                                                                }
                                                                                let _e1304_ = buf_r[_e993_];
                                                                                let _e1305_ = (_e992_ + 42u);
                                                                                if (_e1305_ < 320u) {
                                                                                } else {
                                                                                    break;
                                                                                }
                                                                                let _e1308_ = buf_r[_e1305_];
                                                                                phi_2150_ = 1u;
                                                                                phi_2153_ = ((0.5f * _e1298_) + (_e1301_ * (_e1304_ + _e1308_)));
                                                                                loop {
                                                                                    let _e1313_ = phi_2150_;
                                                                                    let _e1315_ = phi_2153_;
                                                                                    local_43_ = _e1315_;
                                                                                    let _e1316_ = (_e1313_ < 6u);
                                                                                    if _e1316_ {
                                                                                        if _e1316_ {
                                                                                        } else {
                                                                                            phi_12027_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e1318_ = local_22_[_e1313_];
                                                                                        let _e1319_ = (2u * _e1313_);
                                                                                        let _e1320_ = (_e993_ - _e1319_);
                                                                                        if (_e1320_ < 320u) {
                                                                                        } else {
                                                                                            phi_12027_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e1323_ = buf_r[_e1320_];
                                                                                        let _e1325_ = (_e993_ - (22u - _e1319_));
                                                                                        if (_e1325_ < 320u) {
                                                                                        } else {
                                                                                            phi_12027_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e1328_ = buf_r[_e1325_];
                                                                                        phi_2151_ = (_e1313_ + 1u);
                                                                                        phi_2154_ = (_e1315_ + (_e1318_ * (_e1323_ + _e1328_)));
                                                                                    } else {
                                                                                        phi_2151_ = u32();
                                                                                        phi_2154_ = f32();
                                                                                    }
                                                                                    let _e1334_ = phi_2151_;
                                                                                    let _e1336_ = phi_2154_;
                                                                                    phi_2150_ = _e1334_;
                                                                                    phi_2153_ = _e1336_;
                                                                                    phi_12027_ = _e1181_;
                                                                                    if !(_e1316_) {
                                                                                        break;
                                                                                    }
                                                                                }
                                                                                let _e1339_ = phi_12027_;
                                                                                if _e1339_ {
                                                                                    break;
                                                                                }
                                                                                let _e1341_ = local_43_;
                                                                                let _e1342_ = bitcast<u32>(_e1341_);
                                                                                let _e1343_ = (_e1342_ & 2139095040u);
                                                                                if (_e1343_ == 2139095040u) {
                                                                                    phi_2201_ = true;
                                                                                } else {
                                                                                    phi_2201_ = (_e1343_ == 0u);
                                                                                }
                                                                                let _e1347_ = phi_2201_;
                                                                                phi_2230_ = bitcast<f32>(select(_e1342_, 0u, _e1347_));
                                                                            } else {
                                                                                if (_e993_ < 320u) {
                                                                                } else {
                                                                                    break;
                                                                                }
                                                                                let _e1352_ = buf_r[_e993_];
                                                                                let _e1353_ = bitcast<u32>(_e1352_);
                                                                                let _e1354_ = (_e1353_ & 2139095040u);
                                                                                if (_e1354_ == 2139095040u) {
                                                                                    phi_2224_ = true;
                                                                                } else {
                                                                                    phi_2224_ = (_e1354_ == 0u);
                                                                                }
                                                                                let _e1358_ = phi_2224_;
                                                                                phi_2230_ = bitcast<f32>(select(_e1353_, 0u, _e1358_));
                                                                            }
                                                                            let _e1362_ = phi_2230_;
                                                                            phi_2231_ = _e1362_;
                                                                        }
                                                                        let _e1364_ = phi_2231_;
                                                                        phi_2232_ = _e1364_;
                                                                    }
                                                                    let _e1366_ = phi_2232_;
                                                                    phi_2233_ = _e1366_;
                                                                }
                                                                let _e1368_ = phi_2233_;
                                                                let _e1371_ = ((_e188_ + (_e910_ * _e148_)) + _e989_);
                                                                let _e1372_ = (_e1371_ < _e136_);
                                                                if _e1372_ {
                                                                    if _e1372_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e1371_] = _e1183_;
                                                                }
                                                                if _e170_ {
                                                                } else {
                                                                    let _e1378_ = ((_e188_ + ((_e910_ + 1u) * _e148_)) + _e989_);
                                                                    let _e1379_ = (_e1378_ < _e136_);
                                                                    if _e1379_ {
                                                                        if _e1379_ {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        primary_out.member[_e1378_] = _e1368_;
                                                                    }
                                                                    let _e1382_ = (_e165_ + _e910_);
                                                                    let _e1385_ = ((_e188_ + (_e1382_ * _e148_)) + _e989_);
                                                                    let _e1386_ = (_e1385_ < _e136_);
                                                                    if _e1386_ {
                                                                        if _e1386_ {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        primary_out.member[_e1385_] = _e1183_;
                                                                    }
                                                                    let _e1392_ = ((_e188_ + ((_e1382_ + 1u) * _e148_)) + _e989_);
                                                                    let _e1393_ = (_e1392_ < _e136_);
                                                                    if _e1393_ {
                                                                        if _e1393_ {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        primary_out.member[_e1392_] = _e1368_;
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    } else {
                                                        if (_e911_ < _e148_) {
                                                            if _e933_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e1397_ = buf_l[_e932_];
                                                            if _e933_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e1398_ = buf_r[_e932_];
                                                            let _e1401_ = ((_e188_ + (_e910_ * _e148_)) + _e911_);
                                                            let _e1402_ = (_e1401_ < _e136_);
                                                            if _e1402_ {
                                                                if _e1402_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                primary_out.member[_e1401_] = _e1397_;
                                                            }
                                                            if _e170_ {
                                                            } else {
                                                                let _e1408_ = ((_e188_ + ((_e910_ + 1u) * _e148_)) + _e911_);
                                                                let _e1409_ = (_e1408_ < _e136_);
                                                                if _e1409_ {
                                                                    if _e1409_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e1408_] = _e1398_;
                                                                }
                                                                let _e1412_ = (_e165_ + _e910_);
                                                                let _e1415_ = ((_e188_ + (_e1412_ * _e148_)) + _e911_);
                                                                let _e1416_ = (_e1415_ < _e136_);
                                                                if _e1416_ {
                                                                    if _e1416_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e1415_] = _e1397_;
                                                                }
                                                                let _e1422_ = ((_e188_ + ((_e1412_ + 1u) * _e148_)) + _e911_);
                                                                let _e1423_ = (_e1422_ < _e136_);
                                                                if _e1423_ {
                                                                    if _e1423_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e1422_] = _e1398_;
                                                                }
                                                            }
                                                        }
                                                    }
                                                    workgroupBarrier();
                                                }
                                            }
                                        }
                                    }
                                }
                            } else {
                                if (_e161_ == 2u) {
                                    let _e1429_ = uniforms.member.member_6_;
                                    let _e1431_ = ((_e1429_ & 1u) != 0u);
                                    let _e1434_ = uniforms.member.member_5_;
                                    let _e1435_ = (_e1434_ == 3u);
                                    let _e1436_ = select(1u, 2u, _e1435_);
                                    let _e1441_ = (_e124_.x * 256u);
                                    if (_e124_.y >= _e151_) {
                                    } else {
                                        if (_e124_.z >= _e154_) {
                                        } else {
                                            if (_e1441_ >= _e145_) {
                                            } else {
                                                let _e1446_ = ((_e124_.z * _e151_) + _e124_.y);
                                                let _e1447_ = select(6u, 3u, _e1431_);
                                                if (_e1434_ != 0u) {
                                                    phi_2425_ = (_e1441_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_2425_ = _e1441_;
                                                }
                                                let _e1451_ = phi_2425_;
                                                let _e1452_ = (_e1451_ + _e142_);
                                                if (_e1452_ < _e148_) {
                                                    let _e1455_ = ((_e124_.z * _e148_) + _e1452_);
                                                    let _e1456_ = (_e1455_ < _e134_);
                                                    if _e1456_ {
                                                        if _e1456_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e1459_ = dry_or_upstream_adj.member[_e1455_];
                                                        phi_2444_ = _e1459_;
                                                    } else {
                                                        phi_2444_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e1461_ = phi_2444_;
                                                    phi_2445_ = _e1461_;
                                                } else {
                                                    phi_2445_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e1463_ = phi_2445_;
                                                let _e1465_ = bitcast<u32>(_e1463_.x);
                                                let _e1466_ = (_e1465_ & 2139095040u);
                                                if (_e1466_ == 2139095040u) {
                                                    phi_2457_ = true;
                                                } else {
                                                    phi_2457_ = (_e1466_ == 0u);
                                                }
                                                let _e1470_ = phi_2457_;
                                                let _e1473_ = (_e142_ < 320u);
                                                if _e1473_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e142_] = bitcast<f32>(select(_e1465_, 0u, _e1470_));
                                                if _e1431_ {
                                                    phi_2489_ = 0f;
                                                } else {
                                                    let _e1476_ = bitcast<u32>(_e1463_.y);
                                                    let _e1477_ = (_e1476_ & 2139095040u);
                                                    if (_e1477_ == 2139095040u) {
                                                        phi_2483_ = true;
                                                    } else {
                                                        phi_2483_ = (_e1477_ == 0u);
                                                    }
                                                    let _e1481_ = phi_2483_;
                                                    phi_2489_ = bitcast<f32>(select(_e1476_, 0u, _e1481_));
                                                }
                                                let _e1485_ = phi_2489_;
                                                if _e1473_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e142_] = _e1485_;
                                                workgroupBarrier();
                                                let _e1487_ = (_e1441_ + _e142_);
                                                let _e1488_ = (_e1487_ < _e145_);
                                                if _e1488_ {
                                                    if (_e1434_ == 0u) {
                                                        let _e1490_ = (_e1487_ - _e1451_);
                                                        let _e1491_ = (_e1490_ < 320u);
                                                        if _e1491_ {
                                                            if _e1491_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e1493_ = buf_l[_e1490_];
                                                            let _e1494_ = bitcast<u32>(_e1493_);
                                                            let _e1495_ = (_e1494_ & 2139095040u);
                                                            if (_e1495_ == 2139095040u) {
                                                                phi_2527_ = true;
                                                            } else {
                                                                phi_2527_ = (_e1495_ == 0u);
                                                            }
                                                            let _e1499_ = phi_2527_;
                                                            phi_2533_ = bitcast<f32>(select(_e1494_, 0u, _e1499_));
                                                        } else {
                                                            phi_2533_ = 0f;
                                                        }
                                                        let _e1503_ = phi_2533_;
                                                        phi_11410_ = false;
                                                        phi_2818_ = _e1503_;
                                                    } else {
                                                        let _e1505_ = ((_e1487_ & 1u) != 0u);
                                                        if (_e1434_ == 1u) {
                                                            if _e1505_ {
                                                                let _e1510_ = (((_e1487_ + 15u) >> bitcast<u32>(1i)) - _e1451_);
                                                                if (_e1510_ < 320u) {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e1513_ = buf_l[_e1510_];
                                                                let _e1515_ = bitcast<u32>((0.5f * _e1513_));
                                                                let _e1516_ = (_e1515_ & 2139095040u);
                                                                if (_e1516_ == 2139095040u) {
                                                                    phi_2564_ = true;
                                                                } else {
                                                                    phi_2564_ = (_e1516_ == 0u);
                                                                }
                                                                let _e1520_ = phi_2564_;
                                                                phi_11415_ = false;
                                                                phi_2628_ = bitcast<f32>(select(_e1515_, 0u, _e1520_));
                                                            } else {
                                                                local_15_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                let _e1525_ = ((_e1487_ >> bitcast<u32>(1i)) - _e1451_);
                                                                phi_2573_ = 0u;
                                                                phi_2576_ = 0f;
                                                                loop {
                                                                    let _e1527_ = phi_2573_;
                                                                    let _e1529_ = phi_2576_;
                                                                    local_44_ = _e1529_;
                                                                    let _e1530_ = (_e1527_ < 8u);
                                                                    if _e1530_ {
                                                                        if _e1530_ {
                                                                        } else {
                                                                            phi_11403_ = true;
                                                                            break;
                                                                        }
                                                                        let _e1532_ = local_15_[_e1527_];
                                                                        let _e1533_ = (_e1525_ + _e1527_);
                                                                        if (_e1533_ < 320u) {
                                                                        } else {
                                                                            phi_11403_ = true;
                                                                            break;
                                                                        }
                                                                        let _e1536_ = buf_l[_e1533_];
                                                                        let _e1538_ = ((_e1525_ + 15u) - _e1527_);
                                                                        if (_e1538_ < 320u) {
                                                                        } else {
                                                                            phi_11403_ = true;
                                                                            break;
                                                                        }
                                                                        let _e1541_ = buf_l[_e1538_];
                                                                        phi_2574_ = (_e1527_ + 1u);
                                                                        phi_2577_ = (_e1529_ + (_e1532_ * (_e1536_ + _e1541_)));
                                                                    } else {
                                                                        phi_2574_ = u32();
                                                                        phi_2577_ = f32();
                                                                    }
                                                                    let _e1547_ = phi_2574_;
                                                                    let _e1549_ = phi_2577_;
                                                                    phi_2573_ = _e1547_;
                                                                    phi_2576_ = _e1549_;
                                                                    phi_11403_ = false;
                                                                    if !(_e1530_) {
                                                                        break;
                                                                    }
                                                                }
                                                                let _e1552_ = phi_11403_;
                                                                if _e1552_ {
                                                                    break;
                                                                }
                                                                let _e1554_ = local_44_;
                                                                let _e1555_ = bitcast<u32>(_e1554_);
                                                                let _e1556_ = (_e1555_ & 2139095040u);
                                                                if (_e1556_ == 2139095040u) {
                                                                    phi_2622_ = true;
                                                                } else {
                                                                    phi_2622_ = (_e1556_ == 0u);
                                                                }
                                                                let _e1560_ = phi_2622_;
                                                                phi_11415_ = _e1552_;
                                                                phi_2628_ = bitcast<f32>(select(_e1555_, 0u, _e1560_));
                                                            }
                                                            let _e1564_ = phi_11415_;
                                                            let _e1566_ = phi_2628_;
                                                            phi_11414_ = _e1564_;
                                                            phi_2817_ = _e1566_;
                                                        } else {
                                                            if (_e1434_ == 2u) {
                                                                if _e1505_ {
                                                                    let _e1571_ = (((_e1487_ + 31u) >> bitcast<u32>(1i)) - _e1451_);
                                                                    if (_e1571_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e1574_ = buf_l[_e1571_];
                                                                    let _e1576_ = bitcast<u32>((0.5f * _e1574_));
                                                                    let _e1577_ = (_e1576_ & 2139095040u);
                                                                    if (_e1577_ == 2139095040u) {
                                                                        phi_2657_ = true;
                                                                    } else {
                                                                        phi_2657_ = (_e1577_ == 0u);
                                                                    }
                                                                    let _e1581_ = phi_2657_;
                                                                    phi_11421_ = false;
                                                                    phi_2721_ = bitcast<f32>(select(_e1576_, 0u, _e1581_));
                                                                } else {
                                                                    local_16_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                    let _e1586_ = ((_e1487_ >> bitcast<u32>(1i)) - _e1451_);
                                                                    phi_2666_ = 0u;
                                                                    phi_2669_ = 0f;
                                                                    loop {
                                                                        let _e1588_ = phi_2666_;
                                                                        let _e1590_ = phi_2669_;
                                                                        local_45_ = _e1590_;
                                                                        let _e1591_ = (_e1588_ < 16u);
                                                                        if _e1591_ {
                                                                            if _e1591_ {
                                                                            } else {
                                                                                phi_11400_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1593_ = local_16_[_e1588_];
                                                                            let _e1594_ = (_e1586_ + _e1588_);
                                                                            if (_e1594_ < 320u) {
                                                                            } else {
                                                                                phi_11400_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1597_ = buf_l[_e1594_];
                                                                            let _e1599_ = ((_e1586_ + 31u) - _e1588_);
                                                                            if (_e1599_ < 320u) {
                                                                            } else {
                                                                                phi_11400_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1602_ = buf_l[_e1599_];
                                                                            phi_2667_ = (_e1588_ + 1u);
                                                                            phi_2670_ = (_e1590_ + (_e1593_ * (_e1597_ + _e1602_)));
                                                                        } else {
                                                                            phi_2667_ = u32();
                                                                            phi_2670_ = f32();
                                                                        }
                                                                        let _e1608_ = phi_2667_;
                                                                        let _e1610_ = phi_2670_;
                                                                        phi_2666_ = _e1608_;
                                                                        phi_2669_ = _e1610_;
                                                                        phi_11400_ = false;
                                                                        if !(_e1591_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e1613_ = phi_11400_;
                                                                    if _e1613_ {
                                                                        break;
                                                                    }
                                                                    let _e1615_ = local_45_;
                                                                    let _e1616_ = bitcast<u32>(_e1615_);
                                                                    let _e1617_ = (_e1616_ & 2139095040u);
                                                                    if (_e1617_ == 2139095040u) {
                                                                        phi_2715_ = true;
                                                                    } else {
                                                                        phi_2715_ = (_e1617_ == 0u);
                                                                    }
                                                                    let _e1621_ = phi_2715_;
                                                                    phi_11421_ = _e1613_;
                                                                    phi_2721_ = bitcast<f32>(select(_e1616_, 0u, _e1621_));
                                                                }
                                                                let _e1625_ = phi_11421_;
                                                                let _e1627_ = phi_2721_;
                                                                phi_11420_ = _e1625_;
                                                                phi_2816_ = _e1627_;
                                                            } else {
                                                                if _e1435_ {
                                                                    if _e1505_ {
                                                                        let _e1631_ = (((_e1487_ + 11u) >> bitcast<u32>(1i)) - _e1451_);
                                                                        if (_e1631_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1634_ = buf_l[_e1631_];
                                                                        let _e1636_ = bitcast<u32>((0.5f * _e1634_));
                                                                        let _e1637_ = (_e1636_ & 2139095040u);
                                                                        if (_e1637_ == 2139095040u) {
                                                                            phi_2750_ = true;
                                                                        } else {
                                                                            phi_2750_ = (_e1637_ == 0u);
                                                                        }
                                                                        let _e1641_ = phi_2750_;
                                                                        phi_11427_ = false;
                                                                        phi_2814_ = bitcast<f32>(select(_e1636_, 0u, _e1641_));
                                                                    } else {
                                                                        local_17_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                        let _e1646_ = ((_e1487_ >> bitcast<u32>(1i)) - _e1451_);
                                                                        phi_2759_ = 0u;
                                                                        phi_2762_ = 0f;
                                                                        loop {
                                                                            let _e1648_ = phi_2759_;
                                                                            let _e1650_ = phi_2762_;
                                                                            local_46_ = _e1650_;
                                                                            let _e1651_ = (_e1648_ < 6u);
                                                                            if _e1651_ {
                                                                                if _e1651_ {
                                                                                } else {
                                                                                    phi_11387_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1653_ = local_17_[_e1648_];
                                                                                let _e1654_ = (_e1646_ + _e1648_);
                                                                                if (_e1654_ < 320u) {
                                                                                } else {
                                                                                    phi_11387_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1657_ = buf_l[_e1654_];
                                                                                let _e1659_ = ((_e1646_ + 11u) - _e1648_);
                                                                                if (_e1659_ < 320u) {
                                                                                } else {
                                                                                    phi_11387_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1662_ = buf_l[_e1659_];
                                                                                phi_2760_ = (_e1648_ + 1u);
                                                                                phi_2763_ = (_e1650_ + (_e1653_ * (_e1657_ + _e1662_)));
                                                                            } else {
                                                                                phi_2760_ = u32();
                                                                                phi_2763_ = f32();
                                                                            }
                                                                            let _e1668_ = phi_2760_;
                                                                            let _e1670_ = phi_2763_;
                                                                            phi_2759_ = _e1668_;
                                                                            phi_2762_ = _e1670_;
                                                                            phi_11387_ = false;
                                                                            if !(_e1651_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e1673_ = phi_11387_;
                                                                        if _e1673_ {
                                                                            break;
                                                                        }
                                                                        let _e1675_ = local_46_;
                                                                        let _e1676_ = bitcast<u32>(_e1675_);
                                                                        let _e1677_ = (_e1676_ & 2139095040u);
                                                                        if (_e1677_ == 2139095040u) {
                                                                            phi_2808_ = true;
                                                                        } else {
                                                                            phi_2808_ = (_e1677_ == 0u);
                                                                        }
                                                                        let _e1681_ = phi_2808_;
                                                                        phi_11427_ = _e1673_;
                                                                        phi_2814_ = bitcast<f32>(select(_e1676_, 0u, _e1681_));
                                                                    }
                                                                    let _e1685_ = phi_11427_;
                                                                    let _e1687_ = phi_2814_;
                                                                    phi_11426_ = _e1685_;
                                                                    phi_2815_ = _e1687_;
                                                                } else {
                                                                    phi_11426_ = false;
                                                                    phi_2815_ = 0f;
                                                                }
                                                                let _e1689_ = phi_11426_;
                                                                let _e1691_ = phi_2815_;
                                                                phi_11420_ = _e1689_;
                                                                phi_2816_ = _e1691_;
                                                            }
                                                            let _e1693_ = phi_11420_;
                                                            let _e1695_ = phi_2816_;
                                                            phi_11414_ = _e1693_;
                                                            phi_2817_ = _e1695_;
                                                        }
                                                        let _e1697_ = phi_11414_;
                                                        let _e1699_ = phi_2817_;
                                                        phi_11410_ = _e1697_;
                                                        phi_2818_ = _e1699_;
                                                    }
                                                    let _e1701_ = phi_11410_;
                                                    let _e1703_ = phi_2818_;
                                                    phi_11409_ = _e1701_;
                                                    phi_2819_ = _e1703_;
                                                } else {
                                                    phi_11409_ = false;
                                                    phi_2819_ = 0f;
                                                }
                                                let _e1705_ = phi_11409_;
                                                let _e1707_ = phi_2819_;
                                                if _e1488_ {
                                                    if _e1431_ {
                                                        phi_11443_ = _e1705_;
                                                        phi_3144_ = f32();
                                                    } else {
                                                        if (_e1434_ == 0u) {
                                                            let _e1709_ = (_e1487_ - _e1451_);
                                                            let _e1710_ = (_e1709_ < 320u);
                                                            if _e1710_ {
                                                                if _e1710_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e1712_ = buf_r[_e1709_];
                                                                let _e1713_ = bitcast<u32>(_e1712_);
                                                                let _e1714_ = (_e1713_ & 2139095040u);
                                                                if (_e1714_ == 2139095040u) {
                                                                    phi_2852_ = true;
                                                                } else {
                                                                    phi_2852_ = (_e1714_ == 0u);
                                                                }
                                                                let _e1718_ = phi_2852_;
                                                                phi_2858_ = bitcast<f32>(select(_e1713_, 0u, _e1718_));
                                                            } else {
                                                                phi_2858_ = 0f;
                                                            }
                                                            let _e1722_ = phi_2858_;
                                                            phi_11444_ = _e1705_;
                                                            phi_3143_ = _e1722_;
                                                        } else {
                                                            let _e1724_ = ((_e1487_ & 1u) != 0u);
                                                            if (_e1434_ == 1u) {
                                                                if _e1724_ {
                                                                    let _e1729_ = (((_e1487_ + 15u) >> bitcast<u32>(1i)) - _e1451_);
                                                                    if (_e1729_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e1732_ = buf_r[_e1729_];
                                                                    let _e1734_ = bitcast<u32>((0.5f * _e1732_));
                                                                    let _e1735_ = (_e1734_ & 2139095040u);
                                                                    if (_e1735_ == 2139095040u) {
                                                                        phi_2889_ = true;
                                                                    } else {
                                                                        phi_2889_ = (_e1735_ == 0u);
                                                                    }
                                                                    let _e1739_ = phi_2889_;
                                                                    phi_11449_ = _e1705_;
                                                                    phi_2953_ = bitcast<f32>(select(_e1734_, 0u, _e1739_));
                                                                } else {
                                                                    local_12_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                    let _e1744_ = ((_e1487_ >> bitcast<u32>(1i)) - _e1451_);
                                                                    phi_2898_ = 0u;
                                                                    phi_2901_ = 0f;
                                                                    loop {
                                                                        let _e1746_ = phi_2898_;
                                                                        let _e1748_ = phi_2901_;
                                                                        local_47_ = _e1748_;
                                                                        let _e1749_ = (_e1746_ < 8u);
                                                                        if _e1749_ {
                                                                            if _e1749_ {
                                                                            } else {
                                                                                phi_11435_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1751_ = local_12_[_e1746_];
                                                                            let _e1752_ = (_e1744_ + _e1746_);
                                                                            if (_e1752_ < 320u) {
                                                                            } else {
                                                                                phi_11435_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1755_ = buf_r[_e1752_];
                                                                            let _e1757_ = ((_e1744_ + 15u) - _e1746_);
                                                                            if (_e1757_ < 320u) {
                                                                            } else {
                                                                                phi_11435_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1760_ = buf_r[_e1757_];
                                                                            phi_2899_ = (_e1746_ + 1u);
                                                                            phi_2902_ = (_e1748_ + (_e1751_ * (_e1755_ + _e1760_)));
                                                                        } else {
                                                                            phi_2899_ = u32();
                                                                            phi_2902_ = f32();
                                                                        }
                                                                        let _e1766_ = phi_2899_;
                                                                        let _e1768_ = phi_2902_;
                                                                        phi_2898_ = _e1766_;
                                                                        phi_2901_ = _e1768_;
                                                                        phi_11435_ = _e1705_;
                                                                        if !(_e1749_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e1771_ = phi_11435_;
                                                                    if _e1771_ {
                                                                        break;
                                                                    }
                                                                    let _e1773_ = local_47_;
                                                                    let _e1774_ = bitcast<u32>(_e1773_);
                                                                    let _e1775_ = (_e1774_ & 2139095040u);
                                                                    if (_e1775_ == 2139095040u) {
                                                                        phi_2947_ = true;
                                                                    } else {
                                                                        phi_2947_ = (_e1775_ == 0u);
                                                                    }
                                                                    let _e1779_ = phi_2947_;
                                                                    phi_11449_ = _e1771_;
                                                                    phi_2953_ = bitcast<f32>(select(_e1774_, 0u, _e1779_));
                                                                }
                                                                let _e1783_ = phi_11449_;
                                                                let _e1785_ = phi_2953_;
                                                                phi_11448_ = _e1783_;
                                                                phi_3142_ = _e1785_;
                                                            } else {
                                                                if (_e1434_ == 2u) {
                                                                    if _e1724_ {
                                                                        let _e1790_ = (((_e1487_ + 31u) >> bitcast<u32>(1i)) - _e1451_);
                                                                        if (_e1790_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1793_ = buf_r[_e1790_];
                                                                        let _e1795_ = bitcast<u32>((0.5f * _e1793_));
                                                                        let _e1796_ = (_e1795_ & 2139095040u);
                                                                        if (_e1796_ == 2139095040u) {
                                                                            phi_2982_ = true;
                                                                        } else {
                                                                            phi_2982_ = (_e1796_ == 0u);
                                                                        }
                                                                        let _e1800_ = phi_2982_;
                                                                        phi_11455_ = _e1705_;
                                                                        phi_3046_ = bitcast<f32>(select(_e1795_, 0u, _e1800_));
                                                                    } else {
                                                                        local_13_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                        let _e1805_ = ((_e1487_ >> bitcast<u32>(1i)) - _e1451_);
                                                                        phi_2991_ = 0u;
                                                                        phi_2994_ = 0f;
                                                                        loop {
                                                                            let _e1807_ = phi_2991_;
                                                                            let _e1809_ = phi_2994_;
                                                                            local_48_ = _e1809_;
                                                                            let _e1810_ = (_e1807_ < 16u);
                                                                            if _e1810_ {
                                                                                if _e1810_ {
                                                                                } else {
                                                                                    phi_11432_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1812_ = local_13_[_e1807_];
                                                                                let _e1813_ = (_e1805_ + _e1807_);
                                                                                if (_e1813_ < 320u) {
                                                                                } else {
                                                                                    phi_11432_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1816_ = buf_r[_e1813_];
                                                                                let _e1818_ = ((_e1805_ + 31u) - _e1807_);
                                                                                if (_e1818_ < 320u) {
                                                                                } else {
                                                                                    phi_11432_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1821_ = buf_r[_e1818_];
                                                                                phi_2992_ = (_e1807_ + 1u);
                                                                                phi_2995_ = (_e1809_ + (_e1812_ * (_e1816_ + _e1821_)));
                                                                            } else {
                                                                                phi_2992_ = u32();
                                                                                phi_2995_ = f32();
                                                                            }
                                                                            let _e1827_ = phi_2992_;
                                                                            let _e1829_ = phi_2995_;
                                                                            phi_2991_ = _e1827_;
                                                                            phi_2994_ = _e1829_;
                                                                            phi_11432_ = _e1705_;
                                                                            if !(_e1810_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e1832_ = phi_11432_;
                                                                        if _e1832_ {
                                                                            break;
                                                                        }
                                                                        let _e1834_ = local_48_;
                                                                        let _e1835_ = bitcast<u32>(_e1834_);
                                                                        let _e1836_ = (_e1835_ & 2139095040u);
                                                                        if (_e1836_ == 2139095040u) {
                                                                            phi_3040_ = true;
                                                                        } else {
                                                                            phi_3040_ = (_e1836_ == 0u);
                                                                        }
                                                                        let _e1840_ = phi_3040_;
                                                                        phi_11455_ = _e1832_;
                                                                        phi_3046_ = bitcast<f32>(select(_e1835_, 0u, _e1840_));
                                                                    }
                                                                    let _e1844_ = phi_11455_;
                                                                    let _e1846_ = phi_3046_;
                                                                    phi_11454_ = _e1844_;
                                                                    phi_3141_ = _e1846_;
                                                                } else {
                                                                    if _e1435_ {
                                                                        if _e1724_ {
                                                                            let _e1850_ = (((_e1487_ + 11u) >> bitcast<u32>(1i)) - _e1451_);
                                                                            if (_e1850_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e1853_ = buf_r[_e1850_];
                                                                            let _e1855_ = bitcast<u32>((0.5f * _e1853_));
                                                                            let _e1856_ = (_e1855_ & 2139095040u);
                                                                            if (_e1856_ == 2139095040u) {
                                                                                phi_3075_ = true;
                                                                            } else {
                                                                                phi_3075_ = (_e1856_ == 0u);
                                                                            }
                                                                            let _e1860_ = phi_3075_;
                                                                            phi_11461_ = _e1705_;
                                                                            phi_3139_ = bitcast<f32>(select(_e1855_, 0u, _e1860_));
                                                                        } else {
                                                                            local_14_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                            let _e1865_ = ((_e1487_ >> bitcast<u32>(1i)) - _e1451_);
                                                                            phi_3084_ = 0u;
                                                                            phi_3087_ = 0f;
                                                                            loop {
                                                                                let _e1867_ = phi_3084_;
                                                                                let _e1869_ = phi_3087_;
                                                                                local_49_ = _e1869_;
                                                                                let _e1870_ = (_e1867_ < 6u);
                                                                                if _e1870_ {
                                                                                    if _e1870_ {
                                                                                    } else {
                                                                                        phi_11406_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1872_ = local_14_[_e1867_];
                                                                                    let _e1873_ = (_e1865_ + _e1867_);
                                                                                    if (_e1873_ < 320u) {
                                                                                    } else {
                                                                                        phi_11406_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1876_ = buf_r[_e1873_];
                                                                                    let _e1878_ = ((_e1865_ + 11u) - _e1867_);
                                                                                    if (_e1878_ < 320u) {
                                                                                    } else {
                                                                                        phi_11406_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1881_ = buf_r[_e1878_];
                                                                                    phi_3085_ = (_e1867_ + 1u);
                                                                                    phi_3088_ = (_e1869_ + (_e1872_ * (_e1876_ + _e1881_)));
                                                                                } else {
                                                                                    phi_3085_ = u32();
                                                                                    phi_3088_ = f32();
                                                                                }
                                                                                let _e1887_ = phi_3085_;
                                                                                let _e1889_ = phi_3088_;
                                                                                phi_3084_ = _e1887_;
                                                                                phi_3087_ = _e1889_;
                                                                                phi_11406_ = _e1705_;
                                                                                if !(_e1870_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e1892_ = phi_11406_;
                                                                            if _e1892_ {
                                                                                break;
                                                                            }
                                                                            let _e1894_ = local_49_;
                                                                            let _e1895_ = bitcast<u32>(_e1894_);
                                                                            let _e1896_ = (_e1895_ & 2139095040u);
                                                                            if (_e1896_ == 2139095040u) {
                                                                                phi_3133_ = true;
                                                                            } else {
                                                                                phi_3133_ = (_e1896_ == 0u);
                                                                            }
                                                                            let _e1900_ = phi_3133_;
                                                                            phi_11461_ = _e1892_;
                                                                            phi_3139_ = bitcast<f32>(select(_e1895_, 0u, _e1900_));
                                                                        }
                                                                        let _e1904_ = phi_11461_;
                                                                        let _e1906_ = phi_3139_;
                                                                        phi_11460_ = _e1904_;
                                                                        phi_3140_ = _e1906_;
                                                                    } else {
                                                                        phi_11460_ = _e1705_;
                                                                        phi_3140_ = 0f;
                                                                    }
                                                                    let _e1908_ = phi_11460_;
                                                                    let _e1910_ = phi_3140_;
                                                                    phi_11454_ = _e1908_;
                                                                    phi_3141_ = _e1910_;
                                                                }
                                                                let _e1912_ = phi_11454_;
                                                                let _e1914_ = phi_3141_;
                                                                phi_11448_ = _e1912_;
                                                                phi_3142_ = _e1914_;
                                                            }
                                                            let _e1916_ = phi_11448_;
                                                            let _e1918_ = phi_3142_;
                                                            phi_11444_ = _e1916_;
                                                            phi_3143_ = _e1918_;
                                                        }
                                                        let _e1920_ = phi_11444_;
                                                        let _e1922_ = phi_3143_;
                                                        phi_11443_ = _e1920_;
                                                        phi_3144_ = _e1922_;
                                                    }
                                                    let _e1924_ = phi_11443_;
                                                    let _e1926_ = phi_3144_;
                                                    phi_11442_ = _e1924_;
                                                    phi_3145_ = _e1926_;
                                                } else {
                                                    phi_11442_ = _e1705_;
                                                    phi_3145_ = f32();
                                                }
                                                let _e1928_ = phi_11442_;
                                                let _e1930_ = phi_3145_;
                                                let _e1932_ = select(_e1930_, 0f, select(true, _e1431_, _e1488_));
                                                if _e1488_ {
                                                    let _e1933_ = (_e1487_ + _e1436_);
                                                    let _e1934_ = (_e1933_ < _e145_);
                                                    if _e1934_ {
                                                        if (_e1434_ == 0u) {
                                                            let _e1936_ = (_e1933_ - _e1451_);
                                                            let _e1937_ = (_e1936_ < 320u);
                                                            if _e1937_ {
                                                                if _e1937_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e1939_ = buf_l[_e1936_];
                                                                let _e1940_ = bitcast<u32>(_e1939_);
                                                                let _e1941_ = (_e1940_ & 2139095040u);
                                                                if (_e1941_ == 2139095040u) {
                                                                    phi_3186_ = true;
                                                                } else {
                                                                    phi_3186_ = (_e1941_ == 0u);
                                                                }
                                                                let _e1945_ = phi_3186_;
                                                                phi_3192_ = bitcast<f32>(select(_e1940_, 0u, _e1945_));
                                                            } else {
                                                                phi_3192_ = 0f;
                                                            }
                                                            let _e1949_ = phi_3192_;
                                                            phi_11478_ = _e1928_;
                                                            phi_3477_ = _e1949_;
                                                        } else {
                                                            let _e1951_ = ((_e1933_ & 1u) != 0u);
                                                            if (_e1434_ == 1u) {
                                                                if _e1951_ {
                                                                    let _e1956_ = (((_e1933_ + 15u) >> bitcast<u32>(1i)) - _e1451_);
                                                                    if (_e1956_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e1959_ = buf_l[_e1956_];
                                                                    let _e1961_ = bitcast<u32>((0.5f * _e1959_));
                                                                    let _e1962_ = (_e1961_ & 2139095040u);
                                                                    if (_e1962_ == 2139095040u) {
                                                                        phi_3223_ = true;
                                                                    } else {
                                                                        phi_3223_ = (_e1962_ == 0u);
                                                                    }
                                                                    let _e1966_ = phi_3223_;
                                                                    phi_11483_ = _e1928_;
                                                                    phi_3287_ = bitcast<f32>(select(_e1961_, 0u, _e1966_));
                                                                } else {
                                                                    local_9_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                    let _e1971_ = ((_e1933_ >> bitcast<u32>(1i)) - _e1451_);
                                                                    phi_3232_ = 0u;
                                                                    phi_3235_ = 0f;
                                                                    loop {
                                                                        let _e1973_ = phi_3232_;
                                                                        let _e1975_ = phi_3235_;
                                                                        local_50_ = _e1975_;
                                                                        let _e1976_ = (_e1973_ < 8u);
                                                                        if _e1976_ {
                                                                            if _e1976_ {
                                                                            } else {
                                                                                phi_11469_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1978_ = local_9_[_e1973_];
                                                                            let _e1979_ = (_e1971_ + _e1973_);
                                                                            if (_e1979_ < 320u) {
                                                                            } else {
                                                                                phi_11469_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1982_ = buf_l[_e1979_];
                                                                            let _e1984_ = ((_e1971_ + 15u) - _e1973_);
                                                                            if (_e1984_ < 320u) {
                                                                            } else {
                                                                                phi_11469_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1987_ = buf_l[_e1984_];
                                                                            phi_3233_ = (_e1973_ + 1u);
                                                                            phi_3236_ = (_e1975_ + (_e1978_ * (_e1982_ + _e1987_)));
                                                                        } else {
                                                                            phi_3233_ = u32();
                                                                            phi_3236_ = f32();
                                                                        }
                                                                        let _e1993_ = phi_3233_;
                                                                        let _e1995_ = phi_3236_;
                                                                        phi_3232_ = _e1993_;
                                                                        phi_3235_ = _e1995_;
                                                                        phi_11469_ = _e1928_;
                                                                        if !(_e1976_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e1998_ = phi_11469_;
                                                                    if _e1998_ {
                                                                        break;
                                                                    }
                                                                    let _e2000_ = local_50_;
                                                                    let _e2001_ = bitcast<u32>(_e2000_);
                                                                    let _e2002_ = (_e2001_ & 2139095040u);
                                                                    if (_e2002_ == 2139095040u) {
                                                                        phi_3281_ = true;
                                                                    } else {
                                                                        phi_3281_ = (_e2002_ == 0u);
                                                                    }
                                                                    let _e2006_ = phi_3281_;
                                                                    phi_11483_ = _e1998_;
                                                                    phi_3287_ = bitcast<f32>(select(_e2001_, 0u, _e2006_));
                                                                }
                                                                let _e2010_ = phi_11483_;
                                                                let _e2012_ = phi_3287_;
                                                                phi_11482_ = _e2010_;
                                                                phi_3476_ = _e2012_;
                                                            } else {
                                                                if (_e1434_ == 2u) {
                                                                    if _e1951_ {
                                                                        let _e2017_ = (((_e1933_ + 31u) >> bitcast<u32>(1i)) - _e1451_);
                                                                        if (_e2017_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e2020_ = buf_l[_e2017_];
                                                                        let _e2022_ = bitcast<u32>((0.5f * _e2020_));
                                                                        let _e2023_ = (_e2022_ & 2139095040u);
                                                                        if (_e2023_ == 2139095040u) {
                                                                            phi_3316_ = true;
                                                                        } else {
                                                                            phi_3316_ = (_e2023_ == 0u);
                                                                        }
                                                                        let _e2027_ = phi_3316_;
                                                                        phi_11489_ = _e1928_;
                                                                        phi_3380_ = bitcast<f32>(select(_e2022_, 0u, _e2027_));
                                                                    } else {
                                                                        local_10_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                        let _e2032_ = ((_e1933_ >> bitcast<u32>(1i)) - _e1451_);
                                                                        phi_3325_ = 0u;
                                                                        phi_3328_ = 0f;
                                                                        loop {
                                                                            let _e2034_ = phi_3325_;
                                                                            let _e2036_ = phi_3328_;
                                                                            local_51_ = _e2036_;
                                                                            let _e2037_ = (_e2034_ < 16u);
                                                                            if _e2037_ {
                                                                                if _e2037_ {
                                                                                } else {
                                                                                    phi_11466_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2039_ = local_10_[_e2034_];
                                                                                let _e2040_ = (_e2032_ + _e2034_);
                                                                                if (_e2040_ < 320u) {
                                                                                } else {
                                                                                    phi_11466_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2043_ = buf_l[_e2040_];
                                                                                let _e2045_ = ((_e2032_ + 31u) - _e2034_);
                                                                                if (_e2045_ < 320u) {
                                                                                } else {
                                                                                    phi_11466_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2048_ = buf_l[_e2045_];
                                                                                phi_3326_ = (_e2034_ + 1u);
                                                                                phi_3329_ = (_e2036_ + (_e2039_ * (_e2043_ + _e2048_)));
                                                                            } else {
                                                                                phi_3326_ = u32();
                                                                                phi_3329_ = f32();
                                                                            }
                                                                            let _e2054_ = phi_3326_;
                                                                            let _e2056_ = phi_3329_;
                                                                            phi_3325_ = _e2054_;
                                                                            phi_3328_ = _e2056_;
                                                                            phi_11466_ = _e1928_;
                                                                            if !(_e2037_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e2059_ = phi_11466_;
                                                                        if _e2059_ {
                                                                            break;
                                                                        }
                                                                        let _e2061_ = local_51_;
                                                                        let _e2062_ = bitcast<u32>(_e2061_);
                                                                        let _e2063_ = (_e2062_ & 2139095040u);
                                                                        if (_e2063_ == 2139095040u) {
                                                                            phi_3374_ = true;
                                                                        } else {
                                                                            phi_3374_ = (_e2063_ == 0u);
                                                                        }
                                                                        let _e2067_ = phi_3374_;
                                                                        phi_11489_ = _e2059_;
                                                                        phi_3380_ = bitcast<f32>(select(_e2062_, 0u, _e2067_));
                                                                    }
                                                                    let _e2071_ = phi_11489_;
                                                                    let _e2073_ = phi_3380_;
                                                                    phi_11488_ = _e2071_;
                                                                    phi_3475_ = _e2073_;
                                                                } else {
                                                                    if _e1435_ {
                                                                        if _e1951_ {
                                                                            let _e2077_ = (((_e1933_ + 11u) >> bitcast<u32>(1i)) - _e1451_);
                                                                            if (_e2077_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e2080_ = buf_l[_e2077_];
                                                                            let _e2082_ = bitcast<u32>((0.5f * _e2080_));
                                                                            let _e2083_ = (_e2082_ & 2139095040u);
                                                                            if (_e2083_ == 2139095040u) {
                                                                                phi_3409_ = true;
                                                                            } else {
                                                                                phi_3409_ = (_e2083_ == 0u);
                                                                            }
                                                                            let _e2087_ = phi_3409_;
                                                                            phi_11495_ = _e1928_;
                                                                            phi_3473_ = bitcast<f32>(select(_e2082_, 0u, _e2087_));
                                                                        } else {
                                                                            local_11_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                            let _e2092_ = ((_e1933_ >> bitcast<u32>(1i)) - _e1451_);
                                                                            phi_3418_ = 0u;
                                                                            phi_3421_ = 0f;
                                                                            loop {
                                                                                let _e2094_ = phi_3418_;
                                                                                let _e2096_ = phi_3421_;
                                                                                local_52_ = _e2096_;
                                                                                let _e2097_ = (_e2094_ < 6u);
                                                                                if _e2097_ {
                                                                                    if _e2097_ {
                                                                                    } else {
                                                                                        phi_11438_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e2099_ = local_11_[_e2094_];
                                                                                    let _e2100_ = (_e2092_ + _e2094_);
                                                                                    if (_e2100_ < 320u) {
                                                                                    } else {
                                                                                        phi_11438_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e2103_ = buf_l[_e2100_];
                                                                                    let _e2105_ = ((_e2092_ + 11u) - _e2094_);
                                                                                    if (_e2105_ < 320u) {
                                                                                    } else {
                                                                                        phi_11438_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e2108_ = buf_l[_e2105_];
                                                                                    phi_3419_ = (_e2094_ + 1u);
                                                                                    phi_3422_ = (_e2096_ + (_e2099_ * (_e2103_ + _e2108_)));
                                                                                } else {
                                                                                    phi_3419_ = u32();
                                                                                    phi_3422_ = f32();
                                                                                }
                                                                                let _e2114_ = phi_3419_;
                                                                                let _e2116_ = phi_3422_;
                                                                                phi_3418_ = _e2114_;
                                                                                phi_3421_ = _e2116_;
                                                                                phi_11438_ = _e1928_;
                                                                                if !(_e2097_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e2119_ = phi_11438_;
                                                                            if _e2119_ {
                                                                                break;
                                                                            }
                                                                            let _e2121_ = local_52_;
                                                                            let _e2122_ = bitcast<u32>(_e2121_);
                                                                            let _e2123_ = (_e2122_ & 2139095040u);
                                                                            if (_e2123_ == 2139095040u) {
                                                                                phi_3467_ = true;
                                                                            } else {
                                                                                phi_3467_ = (_e2123_ == 0u);
                                                                            }
                                                                            let _e2127_ = phi_3467_;
                                                                            phi_11495_ = _e2119_;
                                                                            phi_3473_ = bitcast<f32>(select(_e2122_, 0u, _e2127_));
                                                                        }
                                                                        let _e2131_ = phi_11495_;
                                                                        let _e2133_ = phi_3473_;
                                                                        phi_11494_ = _e2131_;
                                                                        phi_3474_ = _e2133_;
                                                                    } else {
                                                                        phi_11494_ = _e1928_;
                                                                        phi_3474_ = 0f;
                                                                    }
                                                                    let _e2135_ = phi_11494_;
                                                                    let _e2137_ = phi_3474_;
                                                                    phi_11488_ = _e2135_;
                                                                    phi_3475_ = _e2137_;
                                                                }
                                                                let _e2139_ = phi_11488_;
                                                                let _e2141_ = phi_3475_;
                                                                phi_11482_ = _e2139_;
                                                                phi_3476_ = _e2141_;
                                                            }
                                                            let _e2143_ = phi_11482_;
                                                            let _e2145_ = phi_3476_;
                                                            phi_11478_ = _e2143_;
                                                            phi_3477_ = _e2145_;
                                                        }
                                                        let _e2147_ = phi_11478_;
                                                        let _e2149_ = phi_3477_;
                                                        phi_11477_ = _e2147_;
                                                        phi_3478_ = _e2149_;
                                                    } else {
                                                        phi_11477_ = _e1928_;
                                                        phi_3478_ = f32();
                                                    }
                                                    let _e2151_ = phi_11477_;
                                                    let _e2153_ = phi_3478_;
                                                    phi_11476_ = _e2151_;
                                                    phi_3480_ = _e2153_;
                                                    phi_3481_ = select(true, false, _e1934_);
                                                } else {
                                                    phi_11476_ = _e1928_;
                                                    phi_3480_ = f32();
                                                    phi_3481_ = true;
                                                }
                                                let _e2156_ = phi_11476_;
                                                let _e2158_ = phi_3480_;
                                                let _e2160_ = phi_3481_;
                                                if _e1488_ {
                                                    if _e1431_ {
                                                        phi_11575_ = _e2156_;
                                                        phi_3818_ = f32();
                                                        phi_3819_ = true;
                                                    } else {
                                                        let _e2162_ = (_e1487_ + _e1436_);
                                                        let _e2163_ = (_e2162_ < _e145_);
                                                        if _e2163_ {
                                                            if (_e1434_ == 0u) {
                                                                let _e2165_ = (_e2162_ - _e1451_);
                                                                let _e2166_ = (_e2165_ < 320u);
                                                                if _e2166_ {
                                                                    if _e2166_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e2168_ = buf_r[_e2165_];
                                                                    let _e2169_ = bitcast<u32>(_e2168_);
                                                                    let _e2170_ = (_e2169_ & 2139095040u);
                                                                    if (_e2170_ == 2139095040u) {
                                                                        phi_3524_ = true;
                                                                    } else {
                                                                        phi_3524_ = (_e2170_ == 0u);
                                                                    }
                                                                    let _e2174_ = phi_3524_;
                                                                    phi_3530_ = bitcast<f32>(select(_e2169_, 0u, _e2174_));
                                                                } else {
                                                                    phi_3530_ = 0f;
                                                                }
                                                                let _e2178_ = phi_3530_;
                                                                phi_11577_ = _e2156_;
                                                                phi_3815_ = _e2178_;
                                                            } else {
                                                                let _e2180_ = ((_e2162_ & 1u) != 0u);
                                                                if (_e1434_ == 1u) {
                                                                    if _e2180_ {
                                                                        let _e2185_ = (((_e2162_ + 15u) >> bitcast<u32>(1i)) - _e1451_);
                                                                        if (_e2185_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e2188_ = buf_r[_e2185_];
                                                                        let _e2190_ = bitcast<u32>((0.5f * _e2188_));
                                                                        let _e2191_ = (_e2190_ & 2139095040u);
                                                                        if (_e2191_ == 2139095040u) {
                                                                            phi_3561_ = true;
                                                                        } else {
                                                                            phi_3561_ = (_e2191_ == 0u);
                                                                        }
                                                                        let _e2195_ = phi_3561_;
                                                                        phi_11582_ = _e2156_;
                                                                        phi_3625_ = bitcast<f32>(select(_e2190_, 0u, _e2195_));
                                                                    } else {
                                                                        local_6_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                        let _e2200_ = ((_e2162_ >> bitcast<u32>(1i)) - _e1451_);
                                                                        phi_3570_ = 0u;
                                                                        phi_3573_ = 0f;
                                                                        loop {
                                                                            let _e2202_ = phi_3570_;
                                                                            let _e2204_ = phi_3573_;
                                                                            local_53_ = _e2204_;
                                                                            let _e2205_ = (_e2202_ < 8u);
                                                                            if _e2205_ {
                                                                                if _e2205_ {
                                                                                } else {
                                                                                    phi_11503_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2207_ = local_6_[_e2202_];
                                                                                let _e2208_ = (_e2200_ + _e2202_);
                                                                                if (_e2208_ < 320u) {
                                                                                } else {
                                                                                    phi_11503_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2211_ = buf_r[_e2208_];
                                                                                let _e2213_ = ((_e2200_ + 15u) - _e2202_);
                                                                                if (_e2213_ < 320u) {
                                                                                } else {
                                                                                    phi_11503_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2216_ = buf_r[_e2213_];
                                                                                phi_3571_ = (_e2202_ + 1u);
                                                                                phi_3574_ = (_e2204_ + (_e2207_ * (_e2211_ + _e2216_)));
                                                                            } else {
                                                                                phi_3571_ = u32();
                                                                                phi_3574_ = f32();
                                                                            }
                                                                            let _e2222_ = phi_3571_;
                                                                            let _e2224_ = phi_3574_;
                                                                            phi_3570_ = _e2222_;
                                                                            phi_3573_ = _e2224_;
                                                                            phi_11503_ = _e2156_;
                                                                            if !(_e2205_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e2227_ = phi_11503_;
                                                                        if _e2227_ {
                                                                            break;
                                                                        }
                                                                        let _e2229_ = local_53_;
                                                                        let _e2230_ = bitcast<u32>(_e2229_);
                                                                        let _e2231_ = (_e2230_ & 2139095040u);
                                                                        if (_e2231_ == 2139095040u) {
                                                                            phi_3619_ = true;
                                                                        } else {
                                                                            phi_3619_ = (_e2231_ == 0u);
                                                                        }
                                                                        let _e2235_ = phi_3619_;
                                                                        phi_11582_ = _e2227_;
                                                                        phi_3625_ = bitcast<f32>(select(_e2230_, 0u, _e2235_));
                                                                    }
                                                                    let _e2239_ = phi_11582_;
                                                                    let _e2241_ = phi_3625_;
                                                                    phi_11581_ = _e2239_;
                                                                    phi_3814_ = _e2241_;
                                                                } else {
                                                                    if (_e1434_ == 2u) {
                                                                        if _e2180_ {
                                                                            let _e2246_ = (((_e2162_ + 31u) >> bitcast<u32>(1i)) - _e1451_);
                                                                            if (_e2246_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e2249_ = buf_r[_e2246_];
                                                                            let _e2251_ = bitcast<u32>((0.5f * _e2249_));
                                                                            let _e2252_ = (_e2251_ & 2139095040u);
                                                                            if (_e2252_ == 2139095040u) {
                                                                                phi_3654_ = true;
                                                                            } else {
                                                                                phi_3654_ = (_e2252_ == 0u);
                                                                            }
                                                                            let _e2256_ = phi_3654_;
                                                                            phi_11588_ = _e2156_;
                                                                            phi_3718_ = bitcast<f32>(select(_e2251_, 0u, _e2256_));
                                                                        } else {
                                                                            local_7_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                            let _e2261_ = ((_e2162_ >> bitcast<u32>(1i)) - _e1451_);
                                                                            phi_3663_ = 0u;
                                                                            phi_3666_ = 0f;
                                                                            loop {
                                                                                let _e2263_ = phi_3663_;
                                                                                let _e2265_ = phi_3666_;
                                                                                local_54_ = _e2265_;
                                                                                let _e2266_ = (_e2263_ < 16u);
                                                                                if _e2266_ {
                                                                                    if _e2266_ {
                                                                                    } else {
                                                                                        phi_11500_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e2268_ = local_7_[_e2263_];
                                                                                    let _e2269_ = (_e2261_ + _e2263_);
                                                                                    if (_e2269_ < 320u) {
                                                                                    } else {
                                                                                        phi_11500_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e2272_ = buf_r[_e2269_];
                                                                                    let _e2274_ = ((_e2261_ + 31u) - _e2263_);
                                                                                    if (_e2274_ < 320u) {
                                                                                    } else {
                                                                                        phi_11500_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e2277_ = buf_r[_e2274_];
                                                                                    phi_3664_ = (_e2263_ + 1u);
                                                                                    phi_3667_ = (_e2265_ + (_e2268_ * (_e2272_ + _e2277_)));
                                                                                } else {
                                                                                    phi_3664_ = u32();
                                                                                    phi_3667_ = f32();
                                                                                }
                                                                                let _e2283_ = phi_3664_;
                                                                                let _e2285_ = phi_3667_;
                                                                                phi_3663_ = _e2283_;
                                                                                phi_3666_ = _e2285_;
                                                                                phi_11500_ = _e2156_;
                                                                                if !(_e2266_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e2288_ = phi_11500_;
                                                                            if _e2288_ {
                                                                                break;
                                                                            }
                                                                            let _e2290_ = local_54_;
                                                                            let _e2291_ = bitcast<u32>(_e2290_);
                                                                            let _e2292_ = (_e2291_ & 2139095040u);
                                                                            if (_e2292_ == 2139095040u) {
                                                                                phi_3712_ = true;
                                                                            } else {
                                                                                phi_3712_ = (_e2292_ == 0u);
                                                                            }
                                                                            let _e2296_ = phi_3712_;
                                                                            phi_11588_ = _e2288_;
                                                                            phi_3718_ = bitcast<f32>(select(_e2291_, 0u, _e2296_));
                                                                        }
                                                                        let _e2300_ = phi_11588_;
                                                                        let _e2302_ = phi_3718_;
                                                                        phi_11587_ = _e2300_;
                                                                        phi_3813_ = _e2302_;
                                                                    } else {
                                                                        if _e1435_ {
                                                                            if _e2180_ {
                                                                                let _e2306_ = (((_e2162_ + 11u) >> bitcast<u32>(1i)) - _e1451_);
                                                                                if (_e2306_ < 320u) {
                                                                                } else {
                                                                                    break;
                                                                                }
                                                                                let _e2309_ = buf_r[_e2306_];
                                                                                let _e2311_ = bitcast<u32>((0.5f * _e2309_));
                                                                                let _e2312_ = (_e2311_ & 2139095040u);
                                                                                if (_e2312_ == 2139095040u) {
                                                                                    phi_3747_ = true;
                                                                                } else {
                                                                                    phi_3747_ = (_e2312_ == 0u);
                                                                                }
                                                                                let _e2316_ = phi_3747_;
                                                                                phi_11594_ = _e2156_;
                                                                                phi_3811_ = bitcast<f32>(select(_e2311_, 0u, _e2316_));
                                                                            } else {
                                                                                local_8_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                                let _e2321_ = ((_e2162_ >> bitcast<u32>(1i)) - _e1451_);
                                                                                phi_3756_ = 0u;
                                                                                phi_3759_ = 0f;
                                                                                loop {
                                                                                    let _e2323_ = phi_3756_;
                                                                                    let _e2325_ = phi_3759_;
                                                                                    local_55_ = _e2325_;
                                                                                    let _e2326_ = (_e2323_ < 6u);
                                                                                    if _e2326_ {
                                                                                        if _e2326_ {
                                                                                        } else {
                                                                                            phi_11472_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e2328_ = local_8_[_e2323_];
                                                                                        let _e2329_ = (_e2321_ + _e2323_);
                                                                                        if (_e2329_ < 320u) {
                                                                                        } else {
                                                                                            phi_11472_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e2332_ = buf_r[_e2329_];
                                                                                        let _e2334_ = ((_e2321_ + 11u) - _e2323_);
                                                                                        if (_e2334_ < 320u) {
                                                                                        } else {
                                                                                            phi_11472_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e2337_ = buf_r[_e2334_];
                                                                                        phi_3757_ = (_e2323_ + 1u);
                                                                                        phi_3760_ = (_e2325_ + (_e2328_ * (_e2332_ + _e2337_)));
                                                                                    } else {
                                                                                        phi_3757_ = u32();
                                                                                        phi_3760_ = f32();
                                                                                    }
                                                                                    let _e2343_ = phi_3757_;
                                                                                    let _e2345_ = phi_3760_;
                                                                                    phi_3756_ = _e2343_;
                                                                                    phi_3759_ = _e2345_;
                                                                                    phi_11472_ = _e2156_;
                                                                                    if !(_e2326_) {
                                                                                        break;
                                                                                    }
                                                                                }
                                                                                let _e2348_ = phi_11472_;
                                                                                if _e2348_ {
                                                                                    break;
                                                                                }
                                                                                let _e2350_ = local_55_;
                                                                                let _e2351_ = bitcast<u32>(_e2350_);
                                                                                let _e2352_ = (_e2351_ & 2139095040u);
                                                                                if (_e2352_ == 2139095040u) {
                                                                                    phi_3805_ = true;
                                                                                } else {
                                                                                    phi_3805_ = (_e2352_ == 0u);
                                                                                }
                                                                                let _e2356_ = phi_3805_;
                                                                                phi_11594_ = _e2348_;
                                                                                phi_3811_ = bitcast<f32>(select(_e2351_, 0u, _e2356_));
                                                                            }
                                                                            let _e2360_ = phi_11594_;
                                                                            let _e2362_ = phi_3811_;
                                                                            phi_11593_ = _e2360_;
                                                                            phi_3812_ = _e2362_;
                                                                        } else {
                                                                            phi_11593_ = _e2156_;
                                                                            phi_3812_ = 0f;
                                                                        }
                                                                        let _e2364_ = phi_11593_;
                                                                        let _e2366_ = phi_3812_;
                                                                        phi_11587_ = _e2364_;
                                                                        phi_3813_ = _e2366_;
                                                                    }
                                                                    let _e2368_ = phi_11587_;
                                                                    let _e2370_ = phi_3813_;
                                                                    phi_11581_ = _e2368_;
                                                                    phi_3814_ = _e2370_;
                                                                }
                                                                let _e2372_ = phi_11581_;
                                                                let _e2374_ = phi_3814_;
                                                                phi_11577_ = _e2372_;
                                                                phi_3815_ = _e2374_;
                                                            }
                                                            let _e2376_ = phi_11577_;
                                                            let _e2378_ = phi_3815_;
                                                            phi_11576_ = _e2376_;
                                                            phi_3816_ = _e2378_;
                                                        } else {
                                                            phi_11576_ = _e2156_;
                                                            phi_3816_ = f32();
                                                        }
                                                        let _e2380_ = phi_11576_;
                                                        let _e2382_ = phi_3816_;
                                                        phi_11575_ = _e2380_;
                                                        phi_3818_ = _e2382_;
                                                        phi_3819_ = select(true, false, _e2163_);
                                                    }
                                                    let _e2385_ = phi_11575_;
                                                    let _e2387_ = phi_3818_;
                                                    let _e2389_ = phi_3819_;
                                                    phi_11574_ = _e2385_;
                                                    phi_3820_ = _e2387_;
                                                    phi_3821_ = _e2389_;
                                                } else {
                                                    phi_11574_ = _e2156_;
                                                    phi_3820_ = f32();
                                                    phi_3821_ = true;
                                                }
                                                let _e2391_ = phi_11574_;
                                                let _e2393_ = phi_3820_;
                                                let _e2395_ = phi_3821_;
                                                workgroupBarrier();
                                                let _e2397_ = (_e1446_ * 16u);
                                                let _e2398_ = (_e2397_ < _e132_);
                                                if _e2398_ {
                                                    if _e2398_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2401_ = readout_params.member[_e2397_];
                                                    phi_3838_ = _e2401_;
                                                } else {
                                                    phi_3838_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2403_ = phi_3838_;
                                                let _e2404_ = (_e2397_ + 1u);
                                                let _e2405_ = (_e2404_ < _e132_);
                                                if _e2405_ {
                                                    if _e2405_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2408_ = readout_params.member[_e2404_];
                                                    phi_3851_ = _e2408_;
                                                } else {
                                                    phi_3851_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2410_ = phi_3851_;
                                                let _e2411_ = (_e2397_ + 2u);
                                                let _e2412_ = (_e2411_ < _e132_);
                                                if _e2412_ {
                                                    if _e2412_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2415_ = readout_params.member[_e2411_];
                                                    phi_3864_ = _e2415_;
                                                } else {
                                                    phi_3864_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2417_ = phi_3864_;
                                                local_18_[0] = _e2403_;
                                                local_18_[1] = _e2410_;
                                                local_18_[2] = _e2417_;
                                                let _e2421_ = (_e2397_ + 3u);
                                                let _e2422_ = (_e2421_ < _e132_);
                                                if _e2422_ {
                                                    if _e2422_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2425_ = readout_params.member[_e2421_];
                                                    phi_3880_ = _e2425_;
                                                } else {
                                                    phi_3880_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2427_ = phi_3880_;
                                                let _e2428_ = (_e2397_ + 4u);
                                                let _e2429_ = (_e2428_ < _e132_);
                                                if _e2429_ {
                                                    if _e2429_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2432_ = readout_params.member[_e2428_];
                                                    phi_3893_ = _e2432_;
                                                } else {
                                                    phi_3893_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2434_ = phi_3893_;
                                                let _e2435_ = (_e2397_ + 5u);
                                                let _e2436_ = (_e2435_ < _e132_);
                                                if _e2436_ {
                                                    if _e2436_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2439_ = readout_params.member[_e2435_];
                                                    phi_3906_ = _e2439_;
                                                } else {
                                                    phi_3906_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2441_ = phi_3906_;
                                                let _e2442_ = (_e2397_ + 6u);
                                                let _e2443_ = (_e2442_ < _e132_);
                                                if _e2443_ {
                                                    if _e2443_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2446_ = readout_params.member[_e2442_];
                                                    phi_3919_ = _e2446_;
                                                } else {
                                                    phi_3919_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2448_ = phi_3919_;
                                                let _e2449_ = (_e2397_ + 7u);
                                                let _e2450_ = (_e2449_ < _e132_);
                                                if _e2450_ {
                                                    if _e2450_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2453_ = readout_params.member[_e2449_];
                                                    phi_3932_ = _e2453_;
                                                } else {
                                                    phi_3932_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2455_ = phi_3932_;
                                                let _e2456_ = (_e2397_ + 8u);
                                                let _e2457_ = (_e2456_ < _e132_);
                                                if _e2457_ {
                                                    if _e2457_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2460_ = readout_params.member[_e2456_];
                                                    phi_3945_ = _e2460_;
                                                } else {
                                                    phi_3945_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2462_ = phi_3945_;
                                                local_19_[0] = _e2448_;
                                                local_19_[1] = _e2455_;
                                                local_19_[2] = _e2462_;
                                                let _e2466_ = (_e2397_ + 9u);
                                                let _e2467_ = (_e2466_ < _e132_);
                                                if _e2467_ {
                                                    if _e2467_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2470_ = readout_params.member[_e2466_];
                                                    phi_3961_ = _e2470_;
                                                } else {
                                                    phi_3961_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2472_ = phi_3961_;
                                                let _e2473_ = (_e2397_ + 10u);
                                                let _e2474_ = (_e2473_ < _e132_);
                                                if _e2474_ {
                                                    if _e2474_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2477_ = readout_params.member[_e2473_];
                                                    phi_3974_ = _e2477_;
                                                } else {
                                                    phi_3974_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2479_ = phi_3974_;
                                                let _e2480_ = (_e2397_ + 11u);
                                                let _e2481_ = (_e2480_ < _e132_);
                                                if _e2481_ {
                                                    if _e2481_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2484_ = readout_params.member[_e2480_];
                                                    phi_3987_ = _e2484_;
                                                } else {
                                                    phi_3987_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2486_ = phi_3987_;
                                                let _e2487_ = (_e2397_ + 12u);
                                                let _e2488_ = (_e2487_ < _e132_);
                                                if _e2488_ {
                                                    if _e2488_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2491_ = readout_params.member[_e2487_];
                                                    phi_4000_ = _e2491_;
                                                } else {
                                                    phi_4000_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2493_ = phi_4000_;
                                                let _e2495_ = bitcast<u32>(_e2493_.x);
                                                let _e2496_ = (_e2495_ & 2139095040u);
                                                if (_e2496_ == 2139095040u) {
                                                    phi_4012_ = true;
                                                } else {
                                                    phi_4012_ = (_e2496_ == 0u);
                                                }
                                                let _e2500_ = phi_4012_;
                                                let _e2502_ = bitcast<f32>(select(_e2495_, 0u, _e2500_));
                                                if _e1488_ {
                                                    let _e2503_ = (_e1446_ * _e145_);
                                                    let _e2505_ = ((_e2503_ + _e1487_) * _e1447_);
                                                    let _e2506_ = (_e2505_ < _e128_);
                                                    if _e2506_ {
                                                        if _e2506_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e2509_ = l2_taps.member[_e2505_];
                                                        phi_4039_ = _e2509_;
                                                    } else {
                                                        phi_4039_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e2511_ = phi_4039_;
                                                    let _e2512_ = (_e2505_ + 1u);
                                                    let _e2513_ = (_e2512_ < _e128_);
                                                    if _e2513_ {
                                                        if _e2513_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e2516_ = l2_taps.member[_e2512_];
                                                        phi_4052_ = _e2516_;
                                                    } else {
                                                        phi_4052_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e2518_ = phi_4052_;
                                                    let _e2519_ = (_e2505_ + 2u);
                                                    let _e2520_ = (_e2519_ < _e128_);
                                                    if _e2520_ {
                                                        if _e2520_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e2523_ = l2_taps.member[_e2519_];
                                                        phi_4065_ = _e2523_;
                                                    } else {
                                                        phi_4065_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e2525_ = phi_4065_;
                                                    let _e2526_ = (_e2505_ < _e130_);
                                                    if _e2526_ {
                                                        if _e2526_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e2529_ = l4_taps.member[_e2505_];
                                                        phi_4077_ = _e2529_;
                                                    } else {
                                                        phi_4077_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e2531_ = phi_4077_;
                                                    let _e2532_ = (_e2512_ < _e130_);
                                                    if _e2532_ {
                                                        if _e2532_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e2535_ = l4_taps.member[_e2512_];
                                                        phi_4090_ = _e2535_;
                                                    } else {
                                                        phi_4090_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e2537_ = phi_4090_;
                                                    let _e2538_ = (_e2519_ < _e130_);
                                                    if _e2538_ {
                                                        if _e2538_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e2541_ = l4_taps.member[_e2519_];
                                                        phi_4103_ = _e2541_;
                                                    } else {
                                                        phi_4103_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e2543_ = phi_4103_;
                                                    let _e2544_ = (_e1707_ * _e2502_);
                                                    let _e2545_ = (select(_e2158_, 0f, _e2160_) * _e2502_);
                                                    let _e2601_ = (_e1487_ >= _e1436_);
                                                    if _e2601_ {
                                                        let _e2604_ = ((_e2503_ + (_e1487_ - _e1436_)) * _e1447_);
                                                        let _e2605_ = (_e2604_ < _e128_);
                                                        if _e2605_ {
                                                            if _e2605_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2608_ = l2_taps.member[_e2604_];
                                                            phi_4180_ = _e2608_;
                                                        } else {
                                                            phi_4180_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2610_ = phi_4180_;
                                                        let _e2611_ = (_e2604_ + 1u);
                                                        let _e2612_ = (_e2611_ < _e128_);
                                                        if _e2612_ {
                                                            if _e2612_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2615_ = l2_taps.member[_e2611_];
                                                            phi_4193_ = _e2615_;
                                                        } else {
                                                            phi_4193_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2617_ = phi_4193_;
                                                        let _e2618_ = (_e2604_ + 2u);
                                                        let _e2619_ = (_e2618_ < _e128_);
                                                        if _e2619_ {
                                                            if _e2619_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2622_ = l2_taps.member[_e2618_];
                                                            phi_4206_ = _e2622_;
                                                        } else {
                                                            phi_4206_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2624_ = phi_4206_;
                                                        let _e2625_ = local_18_[0];
                                                        let _e2626_ = local_18_[1];
                                                        let _e2627_ = local_18_[2];
                                                        phi_4260_ = (((((_e2610_.x * _e2625_.x) + (_e2617_.x * _e2626_.x)) + (_e2624_.x * _e2627_.x)) + (((_e2610_.y * _e2625_.y) + (_e2617_.y * _e2626_.y)) + (_e2624_.y * _e2627_.y))) + ((((_e2610_.z * _e2625_.z) + (_e2617_.z * _e2626_.z)) + (_e2624_.z * _e2627_.z)) + (((_e2610_.w * _e2625_.w) + (_e2617_.w * _e2626_.w)) + (_e2624_.w * _e2627_.w))));
                                                    } else {
                                                        phi_4260_ = 0f;
                                                    }
                                                    let _e2676_ = phi_4260_;
                                                    let _e2678_ = (_e1707_ * (_e2676_ + (((((_e2531_.x * _e2427_.x) + (_e2537_.x * _e2434_.x)) + (_e2543_.x * _e2441_.x)) + (((_e2531_.y * _e2427_.y) + (_e2537_.y * _e2434_.y)) + (_e2543_.y * _e2441_.y))) + ((((_e2531_.z * _e2427_.z) + (_e2537_.z * _e2434_.z)) + (_e2543_.z * _e2441_.z)) + (((_e2531_.w * _e2427_.w) + (_e2537_.w * _e2434_.w)) + (_e2543_.w * _e2441_.w))))));
                                                    let _e2683_ = bitcast<u32>((_e2427_.x * _e2544_));
                                                    let _e2684_ = (_e2683_ & 2139095040u);
                                                    if (_e2684_ == 2139095040u) {
                                                        phi_4282_ = true;
                                                    } else {
                                                        phi_4282_ = (_e2684_ == 0u);
                                                    }
                                                    let _e2688_ = phi_4282_;
                                                    let _e2691_ = bitcast<u32>((_e2427_.y * _e2544_));
                                                    let _e2692_ = (_e2691_ & 2139095040u);
                                                    if (_e2692_ == 2139095040u) {
                                                        phi_4298_ = true;
                                                    } else {
                                                        phi_4298_ = (_e2692_ == 0u);
                                                    }
                                                    let _e2696_ = phi_4298_;
                                                    let _e2699_ = bitcast<u32>((_e2427_.z * _e2544_));
                                                    let _e2700_ = (_e2699_ & 2139095040u);
                                                    if (_e2700_ == 2139095040u) {
                                                        phi_4314_ = true;
                                                    } else {
                                                        phi_4314_ = (_e2700_ == 0u);
                                                    }
                                                    let _e2704_ = phi_4314_;
                                                    let _e2707_ = bitcast<u32>((_e2427_.w * _e2544_));
                                                    let _e2708_ = (_e2707_ & 2139095040u);
                                                    if (_e2708_ == 2139095040u) {
                                                        phi_4330_ = true;
                                                    } else {
                                                        phi_4330_ = (_e2708_ == 0u);
                                                    }
                                                    let _e2712_ = phi_4330_;
                                                    let _e2716_ = (_e2505_ < _e138_);
                                                    if _e2716_ {
                                                        if _e2716_ {
                                                        } else {
                                                            break;
                                                        }
                                                        l4_adj_out.member[_e2505_] = vec4<f32>(bitcast<f32>(select(_e2683_, 0u, _e2688_)), bitcast<f32>(select(_e2691_, 0u, _e2696_)), bitcast<f32>(select(_e2699_, 0u, _e2704_)), bitcast<f32>(select(_e2707_, 0u, _e2712_)));
                                                    }
                                                    let _e2723_ = bitcast<u32>((_e2434_.x * _e2544_));
                                                    let _e2724_ = (_e2723_ & 2139095040u);
                                                    if (_e2724_ == 2139095040u) {
                                                        phi_4366_ = true;
                                                    } else {
                                                        phi_4366_ = (_e2724_ == 0u);
                                                    }
                                                    let _e2728_ = phi_4366_;
                                                    let _e2731_ = bitcast<u32>((_e2434_.y * _e2544_));
                                                    let _e2732_ = (_e2731_ & 2139095040u);
                                                    if (_e2732_ == 2139095040u) {
                                                        phi_4382_ = true;
                                                    } else {
                                                        phi_4382_ = (_e2732_ == 0u);
                                                    }
                                                    let _e2736_ = phi_4382_;
                                                    let _e2739_ = bitcast<u32>((_e2434_.z * _e2544_));
                                                    let _e2740_ = (_e2739_ & 2139095040u);
                                                    if (_e2740_ == 2139095040u) {
                                                        phi_4398_ = true;
                                                    } else {
                                                        phi_4398_ = (_e2740_ == 0u);
                                                    }
                                                    let _e2744_ = phi_4398_;
                                                    let _e2747_ = bitcast<u32>((_e2434_.w * _e2544_));
                                                    let _e2748_ = (_e2747_ & 2139095040u);
                                                    if (_e2748_ == 2139095040u) {
                                                        phi_4414_ = true;
                                                    } else {
                                                        phi_4414_ = (_e2748_ == 0u);
                                                    }
                                                    let _e2752_ = phi_4414_;
                                                    let _e2756_ = (_e2512_ < _e138_);
                                                    if _e2756_ {
                                                        if _e2756_ {
                                                        } else {
                                                            break;
                                                        }
                                                        l4_adj_out.member[_e2512_] = vec4<f32>(bitcast<f32>(select(_e2723_, 0u, _e2728_)), bitcast<f32>(select(_e2731_, 0u, _e2736_)), bitcast<f32>(select(_e2739_, 0u, _e2744_)), bitcast<f32>(select(_e2747_, 0u, _e2752_)));
                                                    }
                                                    let _e2763_ = bitcast<u32>((_e2441_.x * _e2544_));
                                                    let _e2764_ = (_e2763_ & 2139095040u);
                                                    if (_e2764_ == 2139095040u) {
                                                        phi_4450_ = true;
                                                    } else {
                                                        phi_4450_ = (_e2764_ == 0u);
                                                    }
                                                    let _e2768_ = phi_4450_;
                                                    let _e2771_ = bitcast<u32>((_e2441_.y * _e2544_));
                                                    let _e2772_ = (_e2771_ & 2139095040u);
                                                    if (_e2772_ == 2139095040u) {
                                                        phi_4466_ = true;
                                                    } else {
                                                        phi_4466_ = (_e2772_ == 0u);
                                                    }
                                                    let _e2776_ = phi_4466_;
                                                    let _e2779_ = bitcast<u32>((_e2441_.z * _e2544_));
                                                    let _e2780_ = (_e2779_ & 2139095040u);
                                                    if (_e2780_ == 2139095040u) {
                                                        phi_4482_ = true;
                                                    } else {
                                                        phi_4482_ = (_e2780_ == 0u);
                                                    }
                                                    let _e2784_ = phi_4482_;
                                                    let _e2787_ = bitcast<u32>((_e2441_.w * _e2544_));
                                                    let _e2788_ = (_e2787_ & 2139095040u);
                                                    if (_e2788_ == 2139095040u) {
                                                        phi_4498_ = true;
                                                    } else {
                                                        phi_4498_ = (_e2788_ == 0u);
                                                    }
                                                    let _e2792_ = phi_4498_;
                                                    let _e2796_ = (_e2519_ < _e138_);
                                                    if _e2796_ {
                                                        if _e2796_ {
                                                        } else {
                                                            break;
                                                        }
                                                        l4_adj_out.member[_e2519_] = vec4<f32>(bitcast<f32>(select(_e2763_, 0u, _e2768_)), bitcast<f32>(select(_e2771_, 0u, _e2776_)), bitcast<f32>(select(_e2779_, 0u, _e2784_)), bitcast<f32>(select(_e2787_, 0u, _e2792_)));
                                                    }
                                                    phi_4516_ = 0u;
                                                    loop {
                                                        let _e2800_ = phi_4516_;
                                                        let _e2801_ = (_e2800_ < 3u);
                                                        if _e2801_ {
                                                            if _e2801_ {
                                                            } else {
                                                                phi_11506_ = true;
                                                                break;
                                                            }
                                                            let _e2803_ = local_18_[_e2800_];
                                                            let _e2812_ = bitcast<u32>((_e2803_.x * _e2545_));
                                                            let _e2813_ = (_e2812_ & 2139095040u);
                                                            if (_e2813_ == 2139095040u) {
                                                                phi_4550_ = true;
                                                            } else {
                                                                phi_4550_ = (_e2813_ == 0u);
                                                            }
                                                            let _e2817_ = phi_4550_;
                                                            let _e2820_ = bitcast<u32>((_e2803_.y * _e2545_));
                                                            let _e2821_ = (_e2820_ & 2139095040u);
                                                            if (_e2821_ == 2139095040u) {
                                                                phi_4566_ = true;
                                                            } else {
                                                                phi_4566_ = (_e2821_ == 0u);
                                                            }
                                                            let _e2825_ = phi_4566_;
                                                            let _e2828_ = bitcast<u32>((_e2803_.z * _e2545_));
                                                            let _e2829_ = (_e2828_ & 2139095040u);
                                                            if (_e2829_ == 2139095040u) {
                                                                phi_4582_ = true;
                                                            } else {
                                                                phi_4582_ = (_e2829_ == 0u);
                                                            }
                                                            let _e2833_ = phi_4582_;
                                                            let _e2836_ = bitcast<u32>((_e2803_.w * _e2545_));
                                                            let _e2837_ = (_e2836_ & 2139095040u);
                                                            if (_e2837_ == 2139095040u) {
                                                                phi_4598_ = true;
                                                            } else {
                                                                phi_4598_ = (_e2837_ == 0u);
                                                            }
                                                            let _e2841_ = phi_4598_;
                                                            let _e2845_ = ((_e2505_ + _e2800_) * 4u);
                                                            let _e2846_ = (_e2845_ < _e136_);
                                                            if _e2846_ {
                                                                if _e2846_ {
                                                                } else {
                                                                    phi_11506_ = true;
                                                                    break;
                                                                }
                                                                primary_out.member[_e2845_] = bitcast<f32>(select(_e2812_, 0u, _e2817_));
                                                            }
                                                            let _e2849_ = (_e2845_ + 1u);
                                                            let _e2850_ = (_e2849_ < _e136_);
                                                            if _e2850_ {
                                                                if _e2850_ {
                                                                } else {
                                                                    phi_11506_ = true;
                                                                    break;
                                                                }
                                                                primary_out.member[_e2849_] = bitcast<f32>(select(_e2820_, 0u, _e2825_));
                                                            }
                                                            let _e2853_ = (_e2845_ + 2u);
                                                            let _e2854_ = (_e2853_ < _e136_);
                                                            if _e2854_ {
                                                                if _e2854_ {
                                                                } else {
                                                                    phi_11506_ = true;
                                                                    break;
                                                                }
                                                                primary_out.member[_e2853_] = bitcast<f32>(select(_e2828_, 0u, _e2833_));
                                                            }
                                                            let _e2857_ = (_e2845_ + 3u);
                                                            let _e2858_ = (_e2857_ < _e136_);
                                                            if _e2858_ {
                                                                if _e2858_ {
                                                                } else {
                                                                    phi_11506_ = true;
                                                                    break;
                                                                }
                                                                primary_out.member[_e2857_] = bitcast<f32>(select(_e2836_, 0u, _e2841_));
                                                            }
                                                            phi_4517_ = (_e2800_ + 1u);
                                                        } else {
                                                            phi_4517_ = u32();
                                                        }
                                                        let _e2863_ = phi_4517_;
                                                        phi_4516_ = _e2863_;
                                                        phi_11506_ = _e2391_;
                                                        if !(_e2801_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e2866_ = phi_11506_;
                                                    if _e2866_ {
                                                        break;
                                                    }
                                                    if _e1431_ {
                                                        phi_11661_ = _e2866_;
                                                        phi_5280_ = _e2678_;
                                                        phi_5281_ = array<vec4<f32>, 3>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                                        phi_5282_ = array<vec4<f32>, 3>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                                    } else {
                                                        let _e2867_ = (_e2505_ + 3u);
                                                        let _e2868_ = (_e2867_ < _e128_);
                                                        if _e2868_ {
                                                            if _e2868_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2871_ = l2_taps.member[_e2867_];
                                                            phi_4665_ = _e2871_;
                                                        } else {
                                                            phi_4665_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2873_ = phi_4665_;
                                                        let _e2874_ = (_e2505_ + 4u);
                                                        let _e2875_ = (_e2874_ < _e128_);
                                                        if _e2875_ {
                                                            if _e2875_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2878_ = l2_taps.member[_e2874_];
                                                            phi_4678_ = _e2878_;
                                                        } else {
                                                            phi_4678_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2880_ = phi_4678_;
                                                        let _e2881_ = (_e2505_ + 5u);
                                                        let _e2882_ = (_e2881_ < _e128_);
                                                        if _e2882_ {
                                                            if _e2882_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2885_ = l2_taps.member[_e2881_];
                                                            phi_4691_ = _e2885_;
                                                        } else {
                                                            phi_4691_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2887_ = phi_4691_;
                                                        let _e2888_ = (_e2867_ < _e130_);
                                                        if _e2888_ {
                                                            if _e2888_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2891_ = l4_taps.member[_e2867_];
                                                            phi_4704_ = _e2891_;
                                                        } else {
                                                            phi_4704_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2893_ = phi_4704_;
                                                        let _e2894_ = (_e2874_ < _e130_);
                                                        if _e2894_ {
                                                            if _e2894_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2897_ = l4_taps.member[_e2874_];
                                                            phi_4717_ = _e2897_;
                                                        } else {
                                                            phi_4717_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2899_ = phi_4717_;
                                                        let _e2900_ = (_e2881_ < _e130_);
                                                        if _e2900_ {
                                                            if _e2900_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2903_ = l4_taps.member[_e2881_];
                                                            phi_4730_ = _e2903_;
                                                        } else {
                                                            phi_4730_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2905_ = phi_4730_;
                                                        let _e2906_ = (_e1932_ * _e2502_);
                                                        let _e2907_ = (select(_e2393_, 0f, _e2395_) * _e2502_);
                                                        if _e2601_ {
                                                            let _e2965_ = ((_e2503_ + (_e1487_ - _e1436_)) * _e1447_);
                                                            let _e2966_ = (_e2965_ + 3u);
                                                            let _e2967_ = (_e2966_ < _e128_);
                                                            if _e2967_ {
                                                                if _e2967_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e2970_ = l2_taps.member[_e2966_];
                                                                phi_4808_ = _e2970_;
                                                            } else {
                                                                phi_4808_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e2972_ = phi_4808_;
                                                            let _e2973_ = (_e2965_ + 4u);
                                                            let _e2974_ = (_e2973_ < _e128_);
                                                            if _e2974_ {
                                                                if _e2974_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e2977_ = l2_taps.member[_e2973_];
                                                                phi_4821_ = _e2977_;
                                                            } else {
                                                                phi_4821_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e2979_ = phi_4821_;
                                                            let _e2980_ = (_e2965_ + 5u);
                                                            let _e2981_ = (_e2980_ < _e128_);
                                                            if _e2981_ {
                                                                if _e2981_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e2984_ = l2_taps.member[_e2980_];
                                                                phi_4834_ = _e2984_;
                                                            } else {
                                                                phi_4834_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e2986_ = phi_4834_;
                                                            let _e2987_ = local_19_[0];
                                                            let _e2988_ = local_19_[1];
                                                            let _e2989_ = local_19_[2];
                                                            phi_4888_ = (((((_e2972_.x * _e2987_.x) + (_e2979_.x * _e2988_.x)) + (_e2986_.x * _e2989_.x)) + (((_e2972_.y * _e2987_.y) + (_e2979_.y * _e2988_.y)) + (_e2986_.y * _e2989_.y))) + ((((_e2972_.z * _e2987_.z) + (_e2979_.z * _e2988_.z)) + (_e2986_.z * _e2989_.z)) + (((_e2972_.w * _e2987_.w) + (_e2979_.w * _e2988_.w)) + (_e2986_.w * _e2989_.w))));
                                                        } else {
                                                            phi_4888_ = 0f;
                                                        }
                                                        let _e3038_ = phi_4888_;
                                                        let _e3046_ = bitcast<u32>((_e2472_.x * _e2906_));
                                                        let _e3047_ = (_e3046_ & 2139095040u);
                                                        if (_e3047_ == 2139095040u) {
                                                            phi_4911_ = true;
                                                        } else {
                                                            phi_4911_ = (_e3047_ == 0u);
                                                        }
                                                        let _e3051_ = phi_4911_;
                                                        let _e3054_ = bitcast<u32>((_e2472_.y * _e2906_));
                                                        let _e3055_ = (_e3054_ & 2139095040u);
                                                        if (_e3055_ == 2139095040u) {
                                                            phi_4927_ = true;
                                                        } else {
                                                            phi_4927_ = (_e3055_ == 0u);
                                                        }
                                                        let _e3059_ = phi_4927_;
                                                        let _e3062_ = bitcast<u32>((_e2472_.z * _e2906_));
                                                        let _e3063_ = (_e3062_ & 2139095040u);
                                                        if (_e3063_ == 2139095040u) {
                                                            phi_4943_ = true;
                                                        } else {
                                                            phi_4943_ = (_e3063_ == 0u);
                                                        }
                                                        let _e3067_ = phi_4943_;
                                                        let _e3070_ = bitcast<u32>((_e2472_.w * _e2906_));
                                                        let _e3071_ = (_e3070_ & 2139095040u);
                                                        if (_e3071_ == 2139095040u) {
                                                            phi_4959_ = true;
                                                        } else {
                                                            phi_4959_ = (_e3071_ == 0u);
                                                        }
                                                        let _e3075_ = phi_4959_;
                                                        let _e3079_ = (_e2867_ < _e138_);
                                                        if _e3079_ {
                                                            if _e3079_ {
                                                            } else {
                                                                break;
                                                            }
                                                            l4_adj_out.member[_e2867_] = vec4<f32>(bitcast<f32>(select(_e3046_, 0u, _e3051_)), bitcast<f32>(select(_e3054_, 0u, _e3059_)), bitcast<f32>(select(_e3062_, 0u, _e3067_)), bitcast<f32>(select(_e3070_, 0u, _e3075_)));
                                                        }
                                                        let _e3086_ = bitcast<u32>((_e2479_.x * _e2906_));
                                                        let _e3087_ = (_e3086_ & 2139095040u);
                                                        if (_e3087_ == 2139095040u) {
                                                            phi_4995_ = true;
                                                        } else {
                                                            phi_4995_ = (_e3087_ == 0u);
                                                        }
                                                        let _e3091_ = phi_4995_;
                                                        let _e3094_ = bitcast<u32>((_e2479_.y * _e2906_));
                                                        let _e3095_ = (_e3094_ & 2139095040u);
                                                        if (_e3095_ == 2139095040u) {
                                                            phi_5011_ = true;
                                                        } else {
                                                            phi_5011_ = (_e3095_ == 0u);
                                                        }
                                                        let _e3099_ = phi_5011_;
                                                        let _e3102_ = bitcast<u32>((_e2479_.z * _e2906_));
                                                        let _e3103_ = (_e3102_ & 2139095040u);
                                                        if (_e3103_ == 2139095040u) {
                                                            phi_5027_ = true;
                                                        } else {
                                                            phi_5027_ = (_e3103_ == 0u);
                                                        }
                                                        let _e3107_ = phi_5027_;
                                                        let _e3110_ = bitcast<u32>((_e2479_.w * _e2906_));
                                                        let _e3111_ = (_e3110_ & 2139095040u);
                                                        if (_e3111_ == 2139095040u) {
                                                            phi_5043_ = true;
                                                        } else {
                                                            phi_5043_ = (_e3111_ == 0u);
                                                        }
                                                        let _e3115_ = phi_5043_;
                                                        let _e3119_ = (_e2874_ < _e138_);
                                                        if _e3119_ {
                                                            if _e3119_ {
                                                            } else {
                                                                break;
                                                            }
                                                            l4_adj_out.member[_e2874_] = vec4<f32>(bitcast<f32>(select(_e3086_, 0u, _e3091_)), bitcast<f32>(select(_e3094_, 0u, _e3099_)), bitcast<f32>(select(_e3102_, 0u, _e3107_)), bitcast<f32>(select(_e3110_, 0u, _e3115_)));
                                                        }
                                                        let _e3126_ = bitcast<u32>((_e2486_.x * _e2906_));
                                                        let _e3127_ = (_e3126_ & 2139095040u);
                                                        if (_e3127_ == 2139095040u) {
                                                            phi_5079_ = true;
                                                        } else {
                                                            phi_5079_ = (_e3127_ == 0u);
                                                        }
                                                        let _e3131_ = phi_5079_;
                                                        let _e3134_ = bitcast<u32>((_e2486_.y * _e2906_));
                                                        let _e3135_ = (_e3134_ & 2139095040u);
                                                        if (_e3135_ == 2139095040u) {
                                                            phi_5095_ = true;
                                                        } else {
                                                            phi_5095_ = (_e3135_ == 0u);
                                                        }
                                                        let _e3139_ = phi_5095_;
                                                        let _e3142_ = bitcast<u32>((_e2486_.z * _e2906_));
                                                        let _e3143_ = (_e3142_ & 2139095040u);
                                                        if (_e3143_ == 2139095040u) {
                                                            phi_5111_ = true;
                                                        } else {
                                                            phi_5111_ = (_e3143_ == 0u);
                                                        }
                                                        let _e3147_ = phi_5111_;
                                                        let _e3150_ = bitcast<u32>((_e2486_.w * _e2906_));
                                                        let _e3151_ = (_e3150_ & 2139095040u);
                                                        if (_e3151_ == 2139095040u) {
                                                            phi_5127_ = true;
                                                        } else {
                                                            phi_5127_ = (_e3151_ == 0u);
                                                        }
                                                        let _e3155_ = phi_5127_;
                                                        let _e3159_ = (_e2881_ < _e138_);
                                                        if _e3159_ {
                                                            if _e3159_ {
                                                            } else {
                                                                break;
                                                            }
                                                            l4_adj_out.member[_e2881_] = vec4<f32>(bitcast<f32>(select(_e3126_, 0u, _e3131_)), bitcast<f32>(select(_e3134_, 0u, _e3139_)), bitcast<f32>(select(_e3142_, 0u, _e3147_)), bitcast<f32>(select(_e3150_, 0u, _e3155_)));
                                                        }
                                                        phi_5145_ = 0u;
                                                        loop {
                                                            let _e3163_ = phi_5145_;
                                                            let _e3164_ = (_e3163_ < 3u);
                                                            if _e3164_ {
                                                                if _e3164_ {
                                                                } else {
                                                                    phi_11599_ = true;
                                                                    break;
                                                                }
                                                                let _e3166_ = local_19_[_e3163_];
                                                                let _e3175_ = bitcast<u32>((_e3166_.x * _e2907_));
                                                                let _e3176_ = (_e3175_ & 2139095040u);
                                                                if (_e3176_ == 2139095040u) {
                                                                    phi_5179_ = true;
                                                                } else {
                                                                    phi_5179_ = (_e3176_ == 0u);
                                                                }
                                                                let _e3180_ = phi_5179_;
                                                                let _e3183_ = bitcast<u32>((_e3166_.y * _e2907_));
                                                                let _e3184_ = (_e3183_ & 2139095040u);
                                                                if (_e3184_ == 2139095040u) {
                                                                    phi_5195_ = true;
                                                                } else {
                                                                    phi_5195_ = (_e3184_ == 0u);
                                                                }
                                                                let _e3188_ = phi_5195_;
                                                                let _e3191_ = bitcast<u32>((_e3166_.z * _e2907_));
                                                                let _e3192_ = (_e3191_ & 2139095040u);
                                                                if (_e3192_ == 2139095040u) {
                                                                    phi_5211_ = true;
                                                                } else {
                                                                    phi_5211_ = (_e3192_ == 0u);
                                                                }
                                                                let _e3196_ = phi_5211_;
                                                                let _e3199_ = bitcast<u32>((_e3166_.w * _e2907_));
                                                                let _e3200_ = (_e3199_ & 2139095040u);
                                                                if (_e3200_ == 2139095040u) {
                                                                    phi_5227_ = true;
                                                                } else {
                                                                    phi_5227_ = (_e3200_ == 0u);
                                                                }
                                                                let _e3204_ = phi_5227_;
                                                                let _e3208_ = ((_e2867_ + _e3163_) * 4u);
                                                                let _e3209_ = (_e3208_ < _e136_);
                                                                if _e3209_ {
                                                                    if _e3209_ {
                                                                    } else {
                                                                        phi_11599_ = true;
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e3208_] = bitcast<f32>(select(_e3175_, 0u, _e3180_));
                                                                }
                                                                let _e3212_ = (_e3208_ + 1u);
                                                                let _e3213_ = (_e3212_ < _e136_);
                                                                if _e3213_ {
                                                                    if _e3213_ {
                                                                    } else {
                                                                        phi_11599_ = true;
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e3212_] = bitcast<f32>(select(_e3183_, 0u, _e3188_));
                                                                }
                                                                let _e3216_ = (_e3208_ + 2u);
                                                                let _e3217_ = (_e3216_ < _e136_);
                                                                if _e3217_ {
                                                                    if _e3217_ {
                                                                    } else {
                                                                        phi_11599_ = true;
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e3216_] = bitcast<f32>(select(_e3191_, 0u, _e3196_));
                                                                }
                                                                let _e3220_ = (_e3208_ + 3u);
                                                                let _e3221_ = (_e3220_ < _e136_);
                                                                if _e3221_ {
                                                                    if _e3221_ {
                                                                    } else {
                                                                        phi_11599_ = true;
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e3220_] = bitcast<f32>(select(_e3199_, 0u, _e3204_));
                                                                }
                                                                phi_5146_ = (_e3163_ + 1u);
                                                            } else {
                                                                phi_5146_ = u32();
                                                            }
                                                            let _e3226_ = phi_5146_;
                                                            phi_5145_ = _e3226_;
                                                            phi_11599_ = _e2866_;
                                                            if !(_e3164_) {
                                                                break;
                                                            }
                                                        }
                                                        let _e3229_ = phi_11599_;
                                                        if _e3229_ {
                                                            break;
                                                        }
                                                        phi_11661_ = _e3229_;
                                                        phi_5280_ = (_e2678_ + (_e1932_ * (_e3038_ + (((((_e2893_.x * _e2472_.x) + (_e2899_.x * _e2479_.x)) + (_e2905_.x * _e2486_.x)) + (((_e2893_.y * _e2472_.y) + (_e2899_.y * _e2479_.y)) + (_e2905_.y * _e2486_.y))) + ((((_e2893_.z * _e2472_.z) + (_e2899_.z * _e2479_.z)) + (_e2905_.z * _e2486_.z)) + (((_e2893_.w * _e2472_.w) + (_e2899_.w * _e2479_.w)) + (_e2905_.w * _e2486_.w)))))));
                                                        phi_5281_ = array<vec4<f32>, 3>((_e2893_ * _e2906_), (_e2899_ * _e2906_), (_e2905_ * _e2906_));
                                                        phi_5282_ = array<vec4<f32>, 3>((_e2873_ * _e2907_), (_e2880_ * _e2907_), (_e2887_ * _e2907_));
                                                    }
                                                    let _e3231_ = phi_11661_;
                                                    let _e3233_ = phi_5280_;
                                                    let _e3235_ = phi_5281_;
                                                    let _e3237_ = phi_5282_;
                                                    phi_11660_ = _e3231_;
                                                    phi_5283_ = _e3233_;
                                                    phi_5284_ = _e3235_;
                                                    phi_5285_ = _e3237_;
                                                    phi_5286_ = array<vec4<f32>, 3>((_e2531_ * _e2544_), (_e2537_ * _e2544_), (_e2543_ * _e2544_));
                                                    phi_5287_ = array<vec4<f32>, 3>((_e2511_ * _e2545_), (_e2518_ * _e2545_), (_e2525_ * _e2545_));
                                                } else {
                                                    phi_11660_ = _e2391_;
                                                    phi_5283_ = 0f;
                                                    phi_5284_ = array<vec4<f32>, 3>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                                    phi_5285_ = array<vec4<f32>, 3>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                                    phi_5286_ = array<vec4<f32>, 3>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                                    phi_5287_ = array<vec4<f32>, 3>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                                }
                                                let _e3239_ = phi_11660_;
                                                let _e3241_ = phi_5283_;
                                                let _e3243_ = phi_5284_;
                                                let _e3245_ = phi_5285_;
                                                let _e3247_ = phi_5286_;
                                                let _e3249_ = phi_5287_;
                                                let _e3255_ = (((_e1446_ * ((_e145_ + 255u) >> bitcast<u32>(8i))) + _e124_.x) * 16u);
                                                let _e3259_ = (_e142_ & 255u);
                                                let _e3260_ = bitcast<u32>(_e3249_[0].x);
                                                let _e3261_ = (_e3260_ & 2139095040u);
                                                if (_e3261_ == 2139095040u) {
                                                    phi_5308_ = true;
                                                } else {
                                                    phi_5308_ = (_e3261_ == 0u);
                                                }
                                                let _e3265_ = phi_5308_;
                                                let _e3268_ = bitcast<u32>(_e3249_[0].y);
                                                let _e3269_ = (_e3268_ & 2139095040u);
                                                if (_e3269_ == 2139095040u) {
                                                    phi_5324_ = true;
                                                } else {
                                                    phi_5324_ = (_e3269_ == 0u);
                                                }
                                                let _e3273_ = phi_5324_;
                                                let _e5509 = subgroupAdd(bitcast<f32>(select(_e3260_, 0u, _e3265_)));
                                                let _e5513 = subgroupAdd(bitcast<f32>(select(_e3268_, 0u, _e3273_)));
                                                let _e3278_ = (_e126_ == 0u);
                                                let _e3281_ = (_e3259_ < 320u);
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3259_] = select(0f, _e5509, _e3278_);
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3259_] = select(0f, _e5513, _e3278_);
                                                workgroupBarrier();
                                                phi_5351_ = 128u;
                                                loop {
                                                    let _e3285_ = phi_5351_;
                                                    let _e3286_ = (_e3285_ > 0u);
                                                    if _e3286_ {
                                                        if (_e3259_ < _e3285_) {
                                                            let _e3288_ = (_e3259_ + _e3285_);
                                                            let _e3289_ = (_e3288_ < 320u);
                                                            if _e3289_ {
                                                            } else {
                                                                phi_11651_ = true;
                                                                break;
                                                            }
                                                            let _e3291_ = buf_l[_e3288_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11651_ = true;
                                                                break;
                                                            }
                                                            let _e3292_ = buf_l[_e3259_];
                                                            buf_l[_e3259_] = (_e3292_ + _e3291_);
                                                            if _e3289_ {
                                                            } else {
                                                                phi_11651_ = true;
                                                                break;
                                                            }
                                                            let _e3295_ = buf_r[_e3288_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11651_ = true;
                                                                break;
                                                            }
                                                            let _e3296_ = buf_r[_e3259_];
                                                            buf_r[_e3259_] = (_e3296_ + _e3295_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_5352_ = (_e3285_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_5352_ = u32();
                                                    }
                                                    let _e3301_ = phi_5352_;
                                                    phi_5351_ = _e3301_;
                                                    phi_11651_ = _e3239_;
                                                    if !(_e3286_) {
                                                        break;
                                                    }
                                                }
                                                let _e3304_ = phi_11651_;
                                                if _e3304_ {
                                                    break;
                                                }
                                                let _e3306_ = buf_l[0];
                                                let _e3307_ = bitcast<u32>(_e3306_);
                                                let _e3308_ = (_e3307_ & 2139095040u);
                                                if (_e3308_ == 2139095040u) {
                                                    phi_5412_ = true;
                                                } else {
                                                    phi_5412_ = (_e3308_ == 0u);
                                                }
                                                let _e3312_ = phi_5412_;
                                                let _e3316_ = buf_r[0];
                                                let _e3317_ = bitcast<u32>(_e3316_);
                                                let _e3318_ = (_e3317_ & 2139095040u);
                                                if (_e3318_ == 2139095040u) {
                                                    phi_5430_ = true;
                                                } else {
                                                    phi_5430_ = (_e3318_ == 0u);
                                                }
                                                let _e3322_ = phi_5430_;
                                                workgroupBarrier();
                                                let _e3327_ = bitcast<u32>(_e3249_[0].z);
                                                let _e3328_ = (_e3327_ & 2139095040u);
                                                if (_e3328_ == 2139095040u) {
                                                    phi_5449_ = true;
                                                } else {
                                                    phi_5449_ = (_e3328_ == 0u);
                                                }
                                                let _e3332_ = phi_5449_;
                                                let _e3335_ = bitcast<u32>(_e3249_[0].w);
                                                let _e3336_ = (_e3335_ & 2139095040u);
                                                if (_e3336_ == 2139095040u) {
                                                    phi_5465_ = true;
                                                } else {
                                                    phi_5465_ = (_e3336_ == 0u);
                                                }
                                                let _e3340_ = phi_5465_;
                                                let _e5612 = subgroupAdd(bitcast<f32>(select(_e3327_, 0u, _e3332_)));
                                                let _e5616 = subgroupAdd(bitcast<f32>(select(_e3335_, 0u, _e3340_)));
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3259_] = select(0f, _e5612, _e3278_);
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3259_] = select(0f, _e5616, _e3278_);
                                                workgroupBarrier();
                                                phi_5492_ = 128u;
                                                loop {
                                                    let _e3348_ = phi_5492_;
                                                    let _e3349_ = (_e3348_ > 0u);
                                                    if _e3349_ {
                                                        if (_e3259_ < _e3348_) {
                                                            let _e3351_ = (_e3259_ + _e3348_);
                                                            let _e3352_ = (_e3351_ < 320u);
                                                            if _e3352_ {
                                                            } else {
                                                                phi_11662_ = true;
                                                                break;
                                                            }
                                                            let _e3354_ = buf_l[_e3351_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11662_ = true;
                                                                break;
                                                            }
                                                            let _e3355_ = buf_l[_e3259_];
                                                            buf_l[_e3259_] = (_e3355_ + _e3354_);
                                                            if _e3352_ {
                                                            } else {
                                                                phi_11662_ = true;
                                                                break;
                                                            }
                                                            let _e3358_ = buf_r[_e3351_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11662_ = true;
                                                                break;
                                                            }
                                                            let _e3359_ = buf_r[_e3259_];
                                                            buf_r[_e3259_] = (_e3359_ + _e3358_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_5493_ = (_e3348_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_5493_ = u32();
                                                    }
                                                    let _e3364_ = phi_5493_;
                                                    phi_5492_ = _e3364_;
                                                    phi_11662_ = _e3304_;
                                                    if !(_e3349_) {
                                                        break;
                                                    }
                                                }
                                                let _e3367_ = phi_11662_;
                                                if _e3367_ {
                                                    break;
                                                }
                                                let _e3368_ = buf_l[0];
                                                let _e3369_ = bitcast<u32>(_e3368_);
                                                let _e3370_ = (_e3369_ & 2139095040u);
                                                if (_e3370_ == 2139095040u) {
                                                    phi_5553_ = true;
                                                } else {
                                                    phi_5553_ = (_e3370_ == 0u);
                                                }
                                                let _e3374_ = phi_5553_;
                                                let _e3377_ = buf_r[0];
                                                let _e3378_ = bitcast<u32>(_e3377_);
                                                let _e3379_ = (_e3378_ & 2139095040u);
                                                if (_e3379_ == 2139095040u) {
                                                    phi_5571_ = true;
                                                } else {
                                                    phi_5571_ = (_e3379_ == 0u);
                                                }
                                                let _e3383_ = phi_5571_;
                                                workgroupBarrier();
                                                let _e3386_ = (_e142_ == 0u);
                                                if _e3386_ {
                                                    let _e3388_ = (_e3255_ < _e140_);
                                                    if _e3388_ {
                                                        if _e3388_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e3255_] = vec4<f32>(bitcast<f32>(select(_e3307_, 0u, _e3312_)), bitcast<f32>(select(_e3317_, 0u, _e3322_)), bitcast<f32>(select(_e3369_, 0u, _e3374_)), bitcast<f32>(select(_e3378_, 0u, _e3383_)));
                                                    }
                                                }
                                                let _e3392_ = (_e3255_ + 1u);
                                                let _e3395_ = bitcast<u32>(_e3249_[1].x);
                                                let _e3396_ = (_e3395_ & 2139095040u);
                                                if (_e3396_ == 2139095040u) {
                                                    phi_5607_ = true;
                                                } else {
                                                    phi_5607_ = (_e3396_ == 0u);
                                                }
                                                let _e3400_ = phi_5607_;
                                                let _e3403_ = bitcast<u32>(_e3249_[1].y);
                                                let _e3404_ = (_e3403_ & 2139095040u);
                                                if (_e3404_ == 2139095040u) {
                                                    phi_5623_ = true;
                                                } else {
                                                    phi_5623_ = (_e3404_ == 0u);
                                                }
                                                let _e3408_ = phi_5623_;
                                                let _e5732 = subgroupAdd(bitcast<f32>(select(_e3395_, 0u, _e3400_)));
                                                let _e5736 = subgroupAdd(bitcast<f32>(select(_e3403_, 0u, _e3408_)));
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3259_] = select(0f, _e5732, _e3278_);
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3259_] = select(0f, _e5736, _e3278_);
                                                workgroupBarrier();
                                                phi_5650_ = 128u;
                                                loop {
                                                    let _e3416_ = phi_5650_;
                                                    let _e3417_ = (_e3416_ > 0u);
                                                    if _e3417_ {
                                                        if (_e3259_ < _e3416_) {
                                                            let _e3419_ = (_e3259_ + _e3416_);
                                                            let _e3420_ = (_e3419_ < 320u);
                                                            if _e3420_ {
                                                            } else {
                                                                phi_11675_ = true;
                                                                break;
                                                            }
                                                            let _e3422_ = buf_l[_e3419_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11675_ = true;
                                                                break;
                                                            }
                                                            let _e3423_ = buf_l[_e3259_];
                                                            buf_l[_e3259_] = (_e3423_ + _e3422_);
                                                            if _e3420_ {
                                                            } else {
                                                                phi_11675_ = true;
                                                                break;
                                                            }
                                                            let _e3426_ = buf_r[_e3419_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11675_ = true;
                                                                break;
                                                            }
                                                            let _e3427_ = buf_r[_e3259_];
                                                            buf_r[_e3259_] = (_e3427_ + _e3426_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_5651_ = (_e3416_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_5651_ = u32();
                                                    }
                                                    let _e3432_ = phi_5651_;
                                                    phi_5650_ = _e3432_;
                                                    phi_11675_ = _e3367_;
                                                    if !(_e3417_) {
                                                        break;
                                                    }
                                                }
                                                let _e3435_ = phi_11675_;
                                                if _e3435_ {
                                                    break;
                                                }
                                                let _e3436_ = buf_l[0];
                                                let _e3437_ = bitcast<u32>(_e3436_);
                                                let _e3438_ = (_e3437_ & 2139095040u);
                                                if (_e3438_ == 2139095040u) {
                                                    phi_5711_ = true;
                                                } else {
                                                    phi_5711_ = (_e3438_ == 0u);
                                                }
                                                let _e3442_ = phi_5711_;
                                                let _e3445_ = buf_r[0];
                                                let _e3446_ = bitcast<u32>(_e3445_);
                                                let _e3447_ = (_e3446_ & 2139095040u);
                                                if (_e3447_ == 2139095040u) {
                                                    phi_5729_ = true;
                                                } else {
                                                    phi_5729_ = (_e3447_ == 0u);
                                                }
                                                let _e3451_ = phi_5729_;
                                                workgroupBarrier();
                                                let _e3456_ = bitcast<u32>(_e3249_[1].z);
                                                let _e3457_ = (_e3456_ & 2139095040u);
                                                if (_e3457_ == 2139095040u) {
                                                    phi_5748_ = true;
                                                } else {
                                                    phi_5748_ = (_e3457_ == 0u);
                                                }
                                                let _e3461_ = phi_5748_;
                                                let _e3464_ = bitcast<u32>(_e3249_[1].w);
                                                let _e3465_ = (_e3464_ & 2139095040u);
                                                if (_e3465_ == 2139095040u) {
                                                    phi_5764_ = true;
                                                } else {
                                                    phi_5764_ = (_e3465_ == 0u);
                                                }
                                                let _e3469_ = phi_5764_;
                                                let _e5831 = subgroupAdd(bitcast<f32>(select(_e3456_, 0u, _e3461_)));
                                                let _e5835 = subgroupAdd(bitcast<f32>(select(_e3464_, 0u, _e3469_)));
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3259_] = select(0f, _e5831, _e3278_);
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3259_] = select(0f, _e5835, _e3278_);
                                                workgroupBarrier();
                                                phi_5791_ = 128u;
                                                loop {
                                                    let _e3477_ = phi_5791_;
                                                    let _e3478_ = (_e3477_ > 0u);
                                                    if _e3478_ {
                                                        if (_e3259_ < _e3477_) {
                                                            let _e3480_ = (_e3259_ + _e3477_);
                                                            let _e3481_ = (_e3480_ < 320u);
                                                            if _e3481_ {
                                                            } else {
                                                                phi_11690_ = true;
                                                                break;
                                                            }
                                                            let _e3483_ = buf_l[_e3480_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11690_ = true;
                                                                break;
                                                            }
                                                            let _e3484_ = buf_l[_e3259_];
                                                            buf_l[_e3259_] = (_e3484_ + _e3483_);
                                                            if _e3481_ {
                                                            } else {
                                                                phi_11690_ = true;
                                                                break;
                                                            }
                                                            let _e3487_ = buf_r[_e3480_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11690_ = true;
                                                                break;
                                                            }
                                                            let _e3488_ = buf_r[_e3259_];
                                                            buf_r[_e3259_] = (_e3488_ + _e3487_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_5792_ = (_e3477_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_5792_ = u32();
                                                    }
                                                    let _e3493_ = phi_5792_;
                                                    phi_5791_ = _e3493_;
                                                    phi_11690_ = _e3435_;
                                                    if !(_e3478_) {
                                                        break;
                                                    }
                                                }
                                                let _e3496_ = phi_11690_;
                                                if _e3496_ {
                                                    break;
                                                }
                                                let _e3497_ = buf_l[0];
                                                let _e3498_ = bitcast<u32>(_e3497_);
                                                let _e3499_ = (_e3498_ & 2139095040u);
                                                if (_e3499_ == 2139095040u) {
                                                    phi_5852_ = true;
                                                } else {
                                                    phi_5852_ = (_e3499_ == 0u);
                                                }
                                                let _e3503_ = phi_5852_;
                                                let _e3506_ = buf_r[0];
                                                let _e3507_ = bitcast<u32>(_e3506_);
                                                let _e3508_ = (_e3507_ & 2139095040u);
                                                if (_e3508_ == 2139095040u) {
                                                    phi_5870_ = true;
                                                } else {
                                                    phi_5870_ = (_e3508_ == 0u);
                                                }
                                                let _e3512_ = phi_5870_;
                                                workgroupBarrier();
                                                if _e3386_ {
                                                    let _e3516_ = (_e3392_ < _e140_);
                                                    if _e3516_ {
                                                        if _e3516_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e3392_] = vec4<f32>(bitcast<f32>(select(_e3437_, 0u, _e3442_)), bitcast<f32>(select(_e3446_, 0u, _e3451_)), bitcast<f32>(select(_e3498_, 0u, _e3503_)), bitcast<f32>(select(_e3507_, 0u, _e3512_)));
                                                    }
                                                }
                                                let _e3520_ = (_e3255_ + 2u);
                                                let _e3523_ = bitcast<u32>(_e3249_[2].x);
                                                let _e3524_ = (_e3523_ & 2139095040u);
                                                if (_e3524_ == 2139095040u) {
                                                    phi_5906_ = true;
                                                } else {
                                                    phi_5906_ = (_e3524_ == 0u);
                                                }
                                                let _e3528_ = phi_5906_;
                                                let _e3531_ = bitcast<u32>(_e3249_[2].y);
                                                let _e3532_ = (_e3531_ & 2139095040u);
                                                if (_e3532_ == 2139095040u) {
                                                    phi_5922_ = true;
                                                } else {
                                                    phi_5922_ = (_e3532_ == 0u);
                                                }
                                                let _e3536_ = phi_5922_;
                                                let _e5949 = subgroupAdd(bitcast<f32>(select(_e3523_, 0u, _e3528_)));
                                                let _e5953 = subgroupAdd(bitcast<f32>(select(_e3531_, 0u, _e3536_)));
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3259_] = select(0f, _e5949, _e3278_);
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3259_] = select(0f, _e5953, _e3278_);
                                                workgroupBarrier();
                                                phi_5949_ = 128u;
                                                loop {
                                                    let _e3544_ = phi_5949_;
                                                    let _e3545_ = (_e3544_ > 0u);
                                                    if _e3545_ {
                                                        if (_e3259_ < _e3544_) {
                                                            let _e3547_ = (_e3259_ + _e3544_);
                                                            let _e3548_ = (_e3547_ < 320u);
                                                            if _e3548_ {
                                                            } else {
                                                                phi_11703_ = true;
                                                                break;
                                                            }
                                                            let _e3550_ = buf_l[_e3547_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11703_ = true;
                                                                break;
                                                            }
                                                            let _e3551_ = buf_l[_e3259_];
                                                            buf_l[_e3259_] = (_e3551_ + _e3550_);
                                                            if _e3548_ {
                                                            } else {
                                                                phi_11703_ = true;
                                                                break;
                                                            }
                                                            let _e3554_ = buf_r[_e3547_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11703_ = true;
                                                                break;
                                                            }
                                                            let _e3555_ = buf_r[_e3259_];
                                                            buf_r[_e3259_] = (_e3555_ + _e3554_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_5950_ = (_e3544_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_5950_ = u32();
                                                    }
                                                    let _e3560_ = phi_5950_;
                                                    phi_5949_ = _e3560_;
                                                    phi_11703_ = _e3496_;
                                                    if !(_e3545_) {
                                                        break;
                                                    }
                                                }
                                                let _e3563_ = phi_11703_;
                                                if _e3563_ {
                                                    break;
                                                }
                                                let _e3564_ = buf_l[0];
                                                let _e3565_ = bitcast<u32>(_e3564_);
                                                let _e3566_ = (_e3565_ & 2139095040u);
                                                if (_e3566_ == 2139095040u) {
                                                    phi_6010_ = true;
                                                } else {
                                                    phi_6010_ = (_e3566_ == 0u);
                                                }
                                                let _e3570_ = phi_6010_;
                                                let _e3573_ = buf_r[0];
                                                let _e3574_ = bitcast<u32>(_e3573_);
                                                let _e3575_ = (_e3574_ & 2139095040u);
                                                if (_e3575_ == 2139095040u) {
                                                    phi_6028_ = true;
                                                } else {
                                                    phi_6028_ = (_e3575_ == 0u);
                                                }
                                                let _e3579_ = phi_6028_;
                                                workgroupBarrier();
                                                let _e3584_ = bitcast<u32>(_e3249_[2].z);
                                                let _e3585_ = (_e3584_ & 2139095040u);
                                                if (_e3585_ == 2139095040u) {
                                                    phi_6047_ = true;
                                                } else {
                                                    phi_6047_ = (_e3585_ == 0u);
                                                }
                                                let _e3589_ = phi_6047_;
                                                let _e3592_ = bitcast<u32>(_e3249_[2].w);
                                                let _e3593_ = (_e3592_ & 2139095040u);
                                                if (_e3593_ == 2139095040u) {
                                                    phi_6063_ = true;
                                                } else {
                                                    phi_6063_ = (_e3593_ == 0u);
                                                }
                                                let _e3597_ = phi_6063_;
                                                let _e6048 = subgroupAdd(bitcast<f32>(select(_e3584_, 0u, _e3589_)));
                                                let _e6052 = subgroupAdd(bitcast<f32>(select(_e3592_, 0u, _e3597_)));
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3259_] = select(0f, _e6048, _e3278_);
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3259_] = select(0f, _e6052, _e3278_);
                                                workgroupBarrier();
                                                phi_6090_ = 128u;
                                                loop {
                                                    let _e3605_ = phi_6090_;
                                                    let _e3606_ = (_e3605_ > 0u);
                                                    if _e3606_ {
                                                        if (_e3259_ < _e3605_) {
                                                            let _e3608_ = (_e3259_ + _e3605_);
                                                            let _e3609_ = (_e3608_ < 320u);
                                                            if _e3609_ {
                                                            } else {
                                                                phi_11718_ = true;
                                                                break;
                                                            }
                                                            let _e3611_ = buf_l[_e3608_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11718_ = true;
                                                                break;
                                                            }
                                                            let _e3612_ = buf_l[_e3259_];
                                                            buf_l[_e3259_] = (_e3612_ + _e3611_);
                                                            if _e3609_ {
                                                            } else {
                                                                phi_11718_ = true;
                                                                break;
                                                            }
                                                            let _e3615_ = buf_r[_e3608_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11718_ = true;
                                                                break;
                                                            }
                                                            let _e3616_ = buf_r[_e3259_];
                                                            buf_r[_e3259_] = (_e3616_ + _e3615_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6091_ = (_e3605_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6091_ = u32();
                                                    }
                                                    let _e3621_ = phi_6091_;
                                                    phi_6090_ = _e3621_;
                                                    phi_11718_ = _e3563_;
                                                    if !(_e3606_) {
                                                        break;
                                                    }
                                                }
                                                let _e3624_ = phi_11718_;
                                                if _e3624_ {
                                                    break;
                                                }
                                                let _e3625_ = buf_l[0];
                                                let _e3626_ = bitcast<u32>(_e3625_);
                                                let _e3627_ = (_e3626_ & 2139095040u);
                                                if (_e3627_ == 2139095040u) {
                                                    phi_6151_ = true;
                                                } else {
                                                    phi_6151_ = (_e3627_ == 0u);
                                                }
                                                let _e3631_ = phi_6151_;
                                                let _e3634_ = buf_r[0];
                                                let _e3635_ = bitcast<u32>(_e3634_);
                                                let _e3636_ = (_e3635_ & 2139095040u);
                                                if (_e3636_ == 2139095040u) {
                                                    phi_6169_ = true;
                                                } else {
                                                    phi_6169_ = (_e3636_ == 0u);
                                                }
                                                let _e3640_ = phi_6169_;
                                                workgroupBarrier();
                                                if _e3386_ {
                                                    let _e3644_ = (_e3520_ < _e140_);
                                                    if _e3644_ {
                                                        if _e3644_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e3520_] = vec4<f32>(bitcast<f32>(select(_e3565_, 0u, _e3570_)), bitcast<f32>(select(_e3574_, 0u, _e3579_)), bitcast<f32>(select(_e3626_, 0u, _e3631_)), bitcast<f32>(select(_e3635_, 0u, _e3640_)));
                                                    }
                                                }
                                                let _e3648_ = (_e3255_ + 3u);
                                                let _e3651_ = bitcast<u32>(_e3247_[0].x);
                                                let _e3652_ = (_e3651_ & 2139095040u);
                                                if (_e3652_ == 2139095040u) {
                                                    phi_6205_ = true;
                                                } else {
                                                    phi_6205_ = (_e3652_ == 0u);
                                                }
                                                let _e3656_ = phi_6205_;
                                                let _e3659_ = bitcast<u32>(_e3247_[0].y);
                                                let _e3660_ = (_e3659_ & 2139095040u);
                                                if (_e3660_ == 2139095040u) {
                                                    phi_6221_ = true;
                                                } else {
                                                    phi_6221_ = (_e3660_ == 0u);
                                                }
                                                let _e3664_ = phi_6221_;
                                                let _e6166 = subgroupAdd(bitcast<f32>(select(_e3651_, 0u, _e3656_)));
                                                let _e6170 = subgroupAdd(bitcast<f32>(select(_e3659_, 0u, _e3664_)));
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3259_] = select(0f, _e6166, _e3278_);
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3259_] = select(0f, _e6170, _e3278_);
                                                workgroupBarrier();
                                                phi_6248_ = 128u;
                                                loop {
                                                    let _e3672_ = phi_6248_;
                                                    let _e3673_ = (_e3672_ > 0u);
                                                    if _e3673_ {
                                                        if (_e3259_ < _e3672_) {
                                                            let _e3675_ = (_e3259_ + _e3672_);
                                                            let _e3676_ = (_e3675_ < 320u);
                                                            if _e3676_ {
                                                            } else {
                                                                phi_11731_ = true;
                                                                break;
                                                            }
                                                            let _e3678_ = buf_l[_e3675_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11731_ = true;
                                                                break;
                                                            }
                                                            let _e3679_ = buf_l[_e3259_];
                                                            buf_l[_e3259_] = (_e3679_ + _e3678_);
                                                            if _e3676_ {
                                                            } else {
                                                                phi_11731_ = true;
                                                                break;
                                                            }
                                                            let _e3682_ = buf_r[_e3675_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11731_ = true;
                                                                break;
                                                            }
                                                            let _e3683_ = buf_r[_e3259_];
                                                            buf_r[_e3259_] = (_e3683_ + _e3682_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6249_ = (_e3672_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6249_ = u32();
                                                    }
                                                    let _e3688_ = phi_6249_;
                                                    phi_6248_ = _e3688_;
                                                    phi_11731_ = _e3624_;
                                                    if !(_e3673_) {
                                                        break;
                                                    }
                                                }
                                                let _e3691_ = phi_11731_;
                                                if _e3691_ {
                                                    break;
                                                }
                                                let _e3692_ = buf_l[0];
                                                let _e3693_ = bitcast<u32>(_e3692_);
                                                let _e3694_ = (_e3693_ & 2139095040u);
                                                if (_e3694_ == 2139095040u) {
                                                    phi_6309_ = true;
                                                } else {
                                                    phi_6309_ = (_e3694_ == 0u);
                                                }
                                                let _e3698_ = phi_6309_;
                                                let _e3701_ = buf_r[0];
                                                let _e3702_ = bitcast<u32>(_e3701_);
                                                let _e3703_ = (_e3702_ & 2139095040u);
                                                if (_e3703_ == 2139095040u) {
                                                    phi_6327_ = true;
                                                } else {
                                                    phi_6327_ = (_e3703_ == 0u);
                                                }
                                                let _e3707_ = phi_6327_;
                                                workgroupBarrier();
                                                let _e3712_ = bitcast<u32>(_e3247_[0].z);
                                                let _e3713_ = (_e3712_ & 2139095040u);
                                                if (_e3713_ == 2139095040u) {
                                                    phi_6346_ = true;
                                                } else {
                                                    phi_6346_ = (_e3713_ == 0u);
                                                }
                                                let _e3717_ = phi_6346_;
                                                let _e3720_ = bitcast<u32>(_e3247_[0].w);
                                                let _e3721_ = (_e3720_ & 2139095040u);
                                                if (_e3721_ == 2139095040u) {
                                                    phi_6362_ = true;
                                                } else {
                                                    phi_6362_ = (_e3721_ == 0u);
                                                }
                                                let _e3725_ = phi_6362_;
                                                let _e6265 = subgroupAdd(bitcast<f32>(select(_e3712_, 0u, _e3717_)));
                                                let _e6269 = subgroupAdd(bitcast<f32>(select(_e3720_, 0u, _e3725_)));
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3259_] = select(0f, _e6265, _e3278_);
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3259_] = select(0f, _e6269, _e3278_);
                                                workgroupBarrier();
                                                phi_6389_ = 128u;
                                                loop {
                                                    let _e3733_ = phi_6389_;
                                                    let _e3734_ = (_e3733_ > 0u);
                                                    if _e3734_ {
                                                        if (_e3259_ < _e3733_) {
                                                            let _e3736_ = (_e3259_ + _e3733_);
                                                            let _e3737_ = (_e3736_ < 320u);
                                                            if _e3737_ {
                                                            } else {
                                                                phi_11746_ = true;
                                                                break;
                                                            }
                                                            let _e3739_ = buf_l[_e3736_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11746_ = true;
                                                                break;
                                                            }
                                                            let _e3740_ = buf_l[_e3259_];
                                                            buf_l[_e3259_] = (_e3740_ + _e3739_);
                                                            if _e3737_ {
                                                            } else {
                                                                phi_11746_ = true;
                                                                break;
                                                            }
                                                            let _e3743_ = buf_r[_e3736_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11746_ = true;
                                                                break;
                                                            }
                                                            let _e3744_ = buf_r[_e3259_];
                                                            buf_r[_e3259_] = (_e3744_ + _e3743_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6390_ = (_e3733_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6390_ = u32();
                                                    }
                                                    let _e3749_ = phi_6390_;
                                                    phi_6389_ = _e3749_;
                                                    phi_11746_ = _e3691_;
                                                    if !(_e3734_) {
                                                        break;
                                                    }
                                                }
                                                let _e3752_ = phi_11746_;
                                                if _e3752_ {
                                                    break;
                                                }
                                                let _e3753_ = buf_l[0];
                                                let _e3754_ = bitcast<u32>(_e3753_);
                                                let _e3755_ = (_e3754_ & 2139095040u);
                                                if (_e3755_ == 2139095040u) {
                                                    phi_6450_ = true;
                                                } else {
                                                    phi_6450_ = (_e3755_ == 0u);
                                                }
                                                let _e3759_ = phi_6450_;
                                                let _e3762_ = buf_r[0];
                                                let _e3763_ = bitcast<u32>(_e3762_);
                                                let _e3764_ = (_e3763_ & 2139095040u);
                                                if (_e3764_ == 2139095040u) {
                                                    phi_6468_ = true;
                                                } else {
                                                    phi_6468_ = (_e3764_ == 0u);
                                                }
                                                let _e3768_ = phi_6468_;
                                                workgroupBarrier();
                                                if _e3386_ {
                                                    let _e3772_ = (_e3648_ < _e140_);
                                                    if _e3772_ {
                                                        if _e3772_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e3648_] = vec4<f32>(bitcast<f32>(select(_e3693_, 0u, _e3698_)), bitcast<f32>(select(_e3702_, 0u, _e3707_)), bitcast<f32>(select(_e3754_, 0u, _e3759_)), bitcast<f32>(select(_e3763_, 0u, _e3768_)));
                                                    }
                                                }
                                                let _e3776_ = (_e3255_ + 4u);
                                                let _e3779_ = bitcast<u32>(_e3247_[1].x);
                                                let _e3780_ = (_e3779_ & 2139095040u);
                                                if (_e3780_ == 2139095040u) {
                                                    phi_6504_ = true;
                                                } else {
                                                    phi_6504_ = (_e3780_ == 0u);
                                                }
                                                let _e3784_ = phi_6504_;
                                                let _e3787_ = bitcast<u32>(_e3247_[1].y);
                                                let _e3788_ = (_e3787_ & 2139095040u);
                                                if (_e3788_ == 2139095040u) {
                                                    phi_6520_ = true;
                                                } else {
                                                    phi_6520_ = (_e3788_ == 0u);
                                                }
                                                let _e3792_ = phi_6520_;
                                                let _e6383 = subgroupAdd(bitcast<f32>(select(_e3779_, 0u, _e3784_)));
                                                let _e6387 = subgroupAdd(bitcast<f32>(select(_e3787_, 0u, _e3792_)));
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3259_] = select(0f, _e6383, _e3278_);
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3259_] = select(0f, _e6387, _e3278_);
                                                workgroupBarrier();
                                                phi_6547_ = 128u;
                                                loop {
                                                    let _e3800_ = phi_6547_;
                                                    let _e3801_ = (_e3800_ > 0u);
                                                    if _e3801_ {
                                                        if (_e3259_ < _e3800_) {
                                                            let _e3803_ = (_e3259_ + _e3800_);
                                                            let _e3804_ = (_e3803_ < 320u);
                                                            if _e3804_ {
                                                            } else {
                                                                phi_11759_ = true;
                                                                break;
                                                            }
                                                            let _e3806_ = buf_l[_e3803_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11759_ = true;
                                                                break;
                                                            }
                                                            let _e3807_ = buf_l[_e3259_];
                                                            buf_l[_e3259_] = (_e3807_ + _e3806_);
                                                            if _e3804_ {
                                                            } else {
                                                                phi_11759_ = true;
                                                                break;
                                                            }
                                                            let _e3810_ = buf_r[_e3803_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11759_ = true;
                                                                break;
                                                            }
                                                            let _e3811_ = buf_r[_e3259_];
                                                            buf_r[_e3259_] = (_e3811_ + _e3810_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6548_ = (_e3800_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6548_ = u32();
                                                    }
                                                    let _e3816_ = phi_6548_;
                                                    phi_6547_ = _e3816_;
                                                    phi_11759_ = _e3752_;
                                                    if !(_e3801_) {
                                                        break;
                                                    }
                                                }
                                                let _e3819_ = phi_11759_;
                                                if _e3819_ {
                                                    break;
                                                }
                                                let _e3820_ = buf_l[0];
                                                let _e3821_ = bitcast<u32>(_e3820_);
                                                let _e3822_ = (_e3821_ & 2139095040u);
                                                if (_e3822_ == 2139095040u) {
                                                    phi_6608_ = true;
                                                } else {
                                                    phi_6608_ = (_e3822_ == 0u);
                                                }
                                                let _e3826_ = phi_6608_;
                                                let _e3829_ = buf_r[0];
                                                let _e3830_ = bitcast<u32>(_e3829_);
                                                let _e3831_ = (_e3830_ & 2139095040u);
                                                if (_e3831_ == 2139095040u) {
                                                    phi_6626_ = true;
                                                } else {
                                                    phi_6626_ = (_e3831_ == 0u);
                                                }
                                                let _e3835_ = phi_6626_;
                                                workgroupBarrier();
                                                let _e3840_ = bitcast<u32>(_e3247_[1].z);
                                                let _e3841_ = (_e3840_ & 2139095040u);
                                                if (_e3841_ == 2139095040u) {
                                                    phi_6645_ = true;
                                                } else {
                                                    phi_6645_ = (_e3841_ == 0u);
                                                }
                                                let _e3845_ = phi_6645_;
                                                let _e3848_ = bitcast<u32>(_e3247_[1].w);
                                                let _e3849_ = (_e3848_ & 2139095040u);
                                                if (_e3849_ == 2139095040u) {
                                                    phi_6661_ = true;
                                                } else {
                                                    phi_6661_ = (_e3849_ == 0u);
                                                }
                                                let _e3853_ = phi_6661_;
                                                let _e6482 = subgroupAdd(bitcast<f32>(select(_e3840_, 0u, _e3845_)));
                                                let _e6486 = subgroupAdd(bitcast<f32>(select(_e3848_, 0u, _e3853_)));
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3259_] = select(0f, _e6482, _e3278_);
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3259_] = select(0f, _e6486, _e3278_);
                                                workgroupBarrier();
                                                phi_6688_ = 128u;
                                                loop {
                                                    let _e3861_ = phi_6688_;
                                                    let _e3862_ = (_e3861_ > 0u);
                                                    if _e3862_ {
                                                        if (_e3259_ < _e3861_) {
                                                            let _e3864_ = (_e3259_ + _e3861_);
                                                            let _e3865_ = (_e3864_ < 320u);
                                                            if _e3865_ {
                                                            } else {
                                                                phi_11774_ = true;
                                                                break;
                                                            }
                                                            let _e3867_ = buf_l[_e3864_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11774_ = true;
                                                                break;
                                                            }
                                                            let _e3868_ = buf_l[_e3259_];
                                                            buf_l[_e3259_] = (_e3868_ + _e3867_);
                                                            if _e3865_ {
                                                            } else {
                                                                phi_11774_ = true;
                                                                break;
                                                            }
                                                            let _e3871_ = buf_r[_e3864_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11774_ = true;
                                                                break;
                                                            }
                                                            let _e3872_ = buf_r[_e3259_];
                                                            buf_r[_e3259_] = (_e3872_ + _e3871_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6689_ = (_e3861_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6689_ = u32();
                                                    }
                                                    let _e3877_ = phi_6689_;
                                                    phi_6688_ = _e3877_;
                                                    phi_11774_ = _e3819_;
                                                    if !(_e3862_) {
                                                        break;
                                                    }
                                                }
                                                let _e3880_ = phi_11774_;
                                                if _e3880_ {
                                                    break;
                                                }
                                                let _e3881_ = buf_l[0];
                                                let _e3882_ = bitcast<u32>(_e3881_);
                                                let _e3883_ = (_e3882_ & 2139095040u);
                                                if (_e3883_ == 2139095040u) {
                                                    phi_6749_ = true;
                                                } else {
                                                    phi_6749_ = (_e3883_ == 0u);
                                                }
                                                let _e3887_ = phi_6749_;
                                                let _e3890_ = buf_r[0];
                                                let _e3891_ = bitcast<u32>(_e3890_);
                                                let _e3892_ = (_e3891_ & 2139095040u);
                                                if (_e3892_ == 2139095040u) {
                                                    phi_6767_ = true;
                                                } else {
                                                    phi_6767_ = (_e3892_ == 0u);
                                                }
                                                let _e3896_ = phi_6767_;
                                                workgroupBarrier();
                                                if _e3386_ {
                                                    let _e3900_ = (_e3776_ < _e140_);
                                                    if _e3900_ {
                                                        if _e3900_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e3776_] = vec4<f32>(bitcast<f32>(select(_e3821_, 0u, _e3826_)), bitcast<f32>(select(_e3830_, 0u, _e3835_)), bitcast<f32>(select(_e3882_, 0u, _e3887_)), bitcast<f32>(select(_e3891_, 0u, _e3896_)));
                                                    }
                                                }
                                                let _e3904_ = (_e3255_ + 5u);
                                                let _e3907_ = bitcast<u32>(_e3247_[2].x);
                                                let _e3908_ = (_e3907_ & 2139095040u);
                                                if (_e3908_ == 2139095040u) {
                                                    phi_6803_ = true;
                                                } else {
                                                    phi_6803_ = (_e3908_ == 0u);
                                                }
                                                let _e3912_ = phi_6803_;
                                                let _e3915_ = bitcast<u32>(_e3247_[2].y);
                                                let _e3916_ = (_e3915_ & 2139095040u);
                                                if (_e3916_ == 2139095040u) {
                                                    phi_6819_ = true;
                                                } else {
                                                    phi_6819_ = (_e3916_ == 0u);
                                                }
                                                let _e3920_ = phi_6819_;
                                                let _e6600 = subgroupAdd(bitcast<f32>(select(_e3907_, 0u, _e3912_)));
                                                let _e6604 = subgroupAdd(bitcast<f32>(select(_e3915_, 0u, _e3920_)));
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3259_] = select(0f, _e6600, _e3278_);
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3259_] = select(0f, _e6604, _e3278_);
                                                workgroupBarrier();
                                                phi_6846_ = 128u;
                                                loop {
                                                    let _e3928_ = phi_6846_;
                                                    let _e3929_ = (_e3928_ > 0u);
                                                    if _e3929_ {
                                                        if (_e3259_ < _e3928_) {
                                                            let _e3931_ = (_e3259_ + _e3928_);
                                                            let _e3932_ = (_e3931_ < 320u);
                                                            if _e3932_ {
                                                            } else {
                                                                phi_11787_ = true;
                                                                break;
                                                            }
                                                            let _e3934_ = buf_l[_e3931_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11787_ = true;
                                                                break;
                                                            }
                                                            let _e3935_ = buf_l[_e3259_];
                                                            buf_l[_e3259_] = (_e3935_ + _e3934_);
                                                            if _e3932_ {
                                                            } else {
                                                                phi_11787_ = true;
                                                                break;
                                                            }
                                                            let _e3938_ = buf_r[_e3931_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11787_ = true;
                                                                break;
                                                            }
                                                            let _e3939_ = buf_r[_e3259_];
                                                            buf_r[_e3259_] = (_e3939_ + _e3938_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6847_ = (_e3928_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6847_ = u32();
                                                    }
                                                    let _e3944_ = phi_6847_;
                                                    phi_6846_ = _e3944_;
                                                    phi_11787_ = _e3880_;
                                                    if !(_e3929_) {
                                                        break;
                                                    }
                                                }
                                                let _e3947_ = phi_11787_;
                                                if _e3947_ {
                                                    break;
                                                }
                                                let _e3948_ = buf_l[0];
                                                let _e3949_ = bitcast<u32>(_e3948_);
                                                let _e3950_ = (_e3949_ & 2139095040u);
                                                if (_e3950_ == 2139095040u) {
                                                    phi_6907_ = true;
                                                } else {
                                                    phi_6907_ = (_e3950_ == 0u);
                                                }
                                                let _e3954_ = phi_6907_;
                                                let _e3957_ = buf_r[0];
                                                let _e3958_ = bitcast<u32>(_e3957_);
                                                let _e3959_ = (_e3958_ & 2139095040u);
                                                if (_e3959_ == 2139095040u) {
                                                    phi_6925_ = true;
                                                } else {
                                                    phi_6925_ = (_e3959_ == 0u);
                                                }
                                                let _e3963_ = phi_6925_;
                                                workgroupBarrier();
                                                let _e3968_ = bitcast<u32>(_e3247_[2].z);
                                                let _e3969_ = (_e3968_ & 2139095040u);
                                                if (_e3969_ == 2139095040u) {
                                                    phi_6944_ = true;
                                                } else {
                                                    phi_6944_ = (_e3969_ == 0u);
                                                }
                                                let _e3973_ = phi_6944_;
                                                let _e3976_ = bitcast<u32>(_e3247_[2].w);
                                                let _e3977_ = (_e3976_ & 2139095040u);
                                                if (_e3977_ == 2139095040u) {
                                                    phi_6960_ = true;
                                                } else {
                                                    phi_6960_ = (_e3977_ == 0u);
                                                }
                                                let _e3981_ = phi_6960_;
                                                let _e6699 = subgroupAdd(bitcast<f32>(select(_e3968_, 0u, _e3973_)));
                                                let _e6703 = subgroupAdd(bitcast<f32>(select(_e3976_, 0u, _e3981_)));
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3259_] = select(0f, _e6699, _e3278_);
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3259_] = select(0f, _e6703, _e3278_);
                                                workgroupBarrier();
                                                phi_6987_ = 128u;
                                                loop {
                                                    let _e3989_ = phi_6987_;
                                                    let _e3990_ = (_e3989_ > 0u);
                                                    if _e3990_ {
                                                        if (_e3259_ < _e3989_) {
                                                            let _e3992_ = (_e3259_ + _e3989_);
                                                            let _e3993_ = (_e3992_ < 320u);
                                                            if _e3993_ {
                                                            } else {
                                                                phi_11802_ = true;
                                                                break;
                                                            }
                                                            let _e3995_ = buf_l[_e3992_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11802_ = true;
                                                                break;
                                                            }
                                                            let _e3996_ = buf_l[_e3259_];
                                                            buf_l[_e3259_] = (_e3996_ + _e3995_);
                                                            if _e3993_ {
                                                            } else {
                                                                phi_11802_ = true;
                                                                break;
                                                            }
                                                            let _e3999_ = buf_r[_e3992_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11802_ = true;
                                                                break;
                                                            }
                                                            let _e4000_ = buf_r[_e3259_];
                                                            buf_r[_e3259_] = (_e4000_ + _e3999_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6988_ = (_e3989_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6988_ = u32();
                                                    }
                                                    let _e4005_ = phi_6988_;
                                                    phi_6987_ = _e4005_;
                                                    phi_11802_ = _e3947_;
                                                    if !(_e3990_) {
                                                        break;
                                                    }
                                                }
                                                let _e4008_ = phi_11802_;
                                                if _e4008_ {
                                                    break;
                                                }
                                                let _e4009_ = buf_l[0];
                                                let _e4010_ = bitcast<u32>(_e4009_);
                                                let _e4011_ = (_e4010_ & 2139095040u);
                                                if (_e4011_ == 2139095040u) {
                                                    phi_7048_ = true;
                                                } else {
                                                    phi_7048_ = (_e4011_ == 0u);
                                                }
                                                let _e4015_ = phi_7048_;
                                                let _e4018_ = buf_r[0];
                                                let _e4019_ = bitcast<u32>(_e4018_);
                                                let _e4020_ = (_e4019_ & 2139095040u);
                                                if (_e4020_ == 2139095040u) {
                                                    phi_7066_ = true;
                                                } else {
                                                    phi_7066_ = (_e4020_ == 0u);
                                                }
                                                let _e4024_ = phi_7066_;
                                                workgroupBarrier();
                                                if _e3386_ {
                                                    let _e4028_ = (_e3904_ < _e140_);
                                                    if _e4028_ {
                                                        if _e4028_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e3904_] = vec4<f32>(bitcast<f32>(select(_e3949_, 0u, _e3954_)), bitcast<f32>(select(_e3958_, 0u, _e3963_)), bitcast<f32>(select(_e4010_, 0u, _e4015_)), bitcast<f32>(select(_e4019_, 0u, _e4024_)));
                                                    }
                                                }
                                                if _e1431_ {
                                                    phi_11992_ = _e4008_;
                                                } else {
                                                    let _e4032_ = (_e3255_ + 6u);
                                                    let _e4035_ = bitcast<u32>(_e3245_[0].x);
                                                    let _e4036_ = (_e4035_ & 2139095040u);
                                                    if (_e4036_ == 2139095040u) {
                                                        phi_7105_ = true;
                                                    } else {
                                                        phi_7105_ = (_e4036_ == 0u);
                                                    }
                                                    let _e4040_ = phi_7105_;
                                                    let _e4043_ = bitcast<u32>(_e3245_[0].y);
                                                    let _e4044_ = (_e4043_ & 2139095040u);
                                                    if (_e4044_ == 2139095040u) {
                                                        phi_7121_ = true;
                                                    } else {
                                                        phi_7121_ = (_e4044_ == 0u);
                                                    }
                                                    let _e4048_ = phi_7121_;
                                                    let _e6817 = subgroupAdd(bitcast<f32>(select(_e4035_, 0u, _e4040_)));
                                                    let _e6821 = subgroupAdd(bitcast<f32>(select(_e4043_, 0u, _e4048_)));
                                                    if _e3281_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3259_] = select(0f, _e6817, _e3278_);
                                                    if _e3281_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3259_] = select(0f, _e6821, _e3278_);
                                                    workgroupBarrier();
                                                    phi_7148_ = 128u;
                                                    loop {
                                                        let _e4056_ = phi_7148_;
                                                        let _e4057_ = (_e4056_ > 0u);
                                                        if _e4057_ {
                                                            if (_e3259_ < _e4056_) {
                                                                let _e4059_ = (_e3259_ + _e4056_);
                                                                let _e4060_ = (_e4059_ < 320u);
                                                                if _e4060_ {
                                                                } else {
                                                                    phi_11815_ = true;
                                                                    break;
                                                                }
                                                                let _e4062_ = buf_l[_e4059_];
                                                                if _e3281_ {
                                                                } else {
                                                                    phi_11815_ = true;
                                                                    break;
                                                                }
                                                                let _e4063_ = buf_l[_e3259_];
                                                                buf_l[_e3259_] = (_e4063_ + _e4062_);
                                                                if _e4060_ {
                                                                } else {
                                                                    phi_11815_ = true;
                                                                    break;
                                                                }
                                                                let _e4066_ = buf_r[_e4059_];
                                                                if _e3281_ {
                                                                } else {
                                                                    phi_11815_ = true;
                                                                    break;
                                                                }
                                                                let _e4067_ = buf_r[_e3259_];
                                                                buf_r[_e3259_] = (_e4067_ + _e4066_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7149_ = (_e4056_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7149_ = u32();
                                                        }
                                                        let _e4072_ = phi_7149_;
                                                        phi_7148_ = _e4072_;
                                                        phi_11815_ = _e4008_;
                                                        if !(_e4057_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4075_ = phi_11815_;
                                                    if _e4075_ {
                                                        break;
                                                    }
                                                    let _e4076_ = buf_l[0];
                                                    let _e4077_ = bitcast<u32>(_e4076_);
                                                    let _e4078_ = (_e4077_ & 2139095040u);
                                                    if (_e4078_ == 2139095040u) {
                                                        phi_7209_ = true;
                                                    } else {
                                                        phi_7209_ = (_e4078_ == 0u);
                                                    }
                                                    let _e4082_ = phi_7209_;
                                                    let _e4085_ = buf_r[0];
                                                    let _e4086_ = bitcast<u32>(_e4085_);
                                                    let _e4087_ = (_e4086_ & 2139095040u);
                                                    if (_e4087_ == 2139095040u) {
                                                        phi_7227_ = true;
                                                    } else {
                                                        phi_7227_ = (_e4087_ == 0u);
                                                    }
                                                    let _e4091_ = phi_7227_;
                                                    workgroupBarrier();
                                                    let _e4096_ = bitcast<u32>(_e3245_[0].z);
                                                    let _e4097_ = (_e4096_ & 2139095040u);
                                                    if (_e4097_ == 2139095040u) {
                                                        phi_7246_ = true;
                                                    } else {
                                                        phi_7246_ = (_e4097_ == 0u);
                                                    }
                                                    let _e4101_ = phi_7246_;
                                                    let _e4104_ = bitcast<u32>(_e3245_[0].w);
                                                    let _e4105_ = (_e4104_ & 2139095040u);
                                                    if (_e4105_ == 2139095040u) {
                                                        phi_7262_ = true;
                                                    } else {
                                                        phi_7262_ = (_e4105_ == 0u);
                                                    }
                                                    let _e4109_ = phi_7262_;
                                                    let _e6916 = subgroupAdd(bitcast<f32>(select(_e4096_, 0u, _e4101_)));
                                                    let _e6920 = subgroupAdd(bitcast<f32>(select(_e4104_, 0u, _e4109_)));
                                                    if _e3281_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3259_] = select(0f, _e6916, _e3278_);
                                                    if _e3281_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3259_] = select(0f, _e6920, _e3278_);
                                                    workgroupBarrier();
                                                    phi_7289_ = 128u;
                                                    loop {
                                                        let _e4117_ = phi_7289_;
                                                        let _e4118_ = (_e4117_ > 0u);
                                                        if _e4118_ {
                                                            if (_e3259_ < _e4117_) {
                                                                let _e4120_ = (_e3259_ + _e4117_);
                                                                let _e4121_ = (_e4120_ < 320u);
                                                                if _e4121_ {
                                                                } else {
                                                                    phi_11830_ = true;
                                                                    break;
                                                                }
                                                                let _e4123_ = buf_l[_e4120_];
                                                                if _e3281_ {
                                                                } else {
                                                                    phi_11830_ = true;
                                                                    break;
                                                                }
                                                                let _e4124_ = buf_l[_e3259_];
                                                                buf_l[_e3259_] = (_e4124_ + _e4123_);
                                                                if _e4121_ {
                                                                } else {
                                                                    phi_11830_ = true;
                                                                    break;
                                                                }
                                                                let _e4127_ = buf_r[_e4120_];
                                                                if _e3281_ {
                                                                } else {
                                                                    phi_11830_ = true;
                                                                    break;
                                                                }
                                                                let _e4128_ = buf_r[_e3259_];
                                                                buf_r[_e3259_] = (_e4128_ + _e4127_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7290_ = (_e4117_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7290_ = u32();
                                                        }
                                                        let _e4133_ = phi_7290_;
                                                        phi_7289_ = _e4133_;
                                                        phi_11830_ = _e4075_;
                                                        if !(_e4118_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4136_ = phi_11830_;
                                                    if _e4136_ {
                                                        break;
                                                    }
                                                    let _e4137_ = buf_l[0];
                                                    let _e4138_ = bitcast<u32>(_e4137_);
                                                    let _e4139_ = (_e4138_ & 2139095040u);
                                                    if (_e4139_ == 2139095040u) {
                                                        phi_7350_ = true;
                                                    } else {
                                                        phi_7350_ = (_e4139_ == 0u);
                                                    }
                                                    let _e4143_ = phi_7350_;
                                                    let _e4146_ = buf_r[0];
                                                    let _e4147_ = bitcast<u32>(_e4146_);
                                                    let _e4148_ = (_e4147_ & 2139095040u);
                                                    if (_e4148_ == 2139095040u) {
                                                        phi_7368_ = true;
                                                    } else {
                                                        phi_7368_ = (_e4148_ == 0u);
                                                    }
                                                    let _e4152_ = phi_7368_;
                                                    workgroupBarrier();
                                                    if _e3386_ {
                                                        let _e4156_ = (_e4032_ < _e140_);
                                                        if _e4156_ {
                                                            if _e4156_ {
                                                            } else {
                                                                break;
                                                            }
                                                            weight_grads.member[_e4032_] = vec4<f32>(bitcast<f32>(select(_e4077_, 0u, _e4082_)), bitcast<f32>(select(_e4086_, 0u, _e4091_)), bitcast<f32>(select(_e4138_, 0u, _e4143_)), bitcast<f32>(select(_e4147_, 0u, _e4152_)));
                                                        }
                                                    }
                                                    let _e4160_ = (_e3255_ + 7u);
                                                    let _e4163_ = bitcast<u32>(_e3245_[1].x);
                                                    let _e4164_ = (_e4163_ & 2139095040u);
                                                    if (_e4164_ == 2139095040u) {
                                                        phi_7404_ = true;
                                                    } else {
                                                        phi_7404_ = (_e4164_ == 0u);
                                                    }
                                                    let _e4168_ = phi_7404_;
                                                    let _e4171_ = bitcast<u32>(_e3245_[1].y);
                                                    let _e4172_ = (_e4171_ & 2139095040u);
                                                    if (_e4172_ == 2139095040u) {
                                                        phi_7420_ = true;
                                                    } else {
                                                        phi_7420_ = (_e4172_ == 0u);
                                                    }
                                                    let _e4176_ = phi_7420_;
                                                    let _e7034 = subgroupAdd(bitcast<f32>(select(_e4163_, 0u, _e4168_)));
                                                    let _e7038 = subgroupAdd(bitcast<f32>(select(_e4171_, 0u, _e4176_)));
                                                    if _e3281_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3259_] = select(0f, _e7034, _e3278_);
                                                    if _e3281_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3259_] = select(0f, _e7038, _e3278_);
                                                    workgroupBarrier();
                                                    phi_7447_ = 128u;
                                                    loop {
                                                        let _e4184_ = phi_7447_;
                                                        let _e4185_ = (_e4184_ > 0u);
                                                        if _e4185_ {
                                                            if (_e3259_ < _e4184_) {
                                                                let _e4187_ = (_e3259_ + _e4184_);
                                                                let _e4188_ = (_e4187_ < 320u);
                                                                if _e4188_ {
                                                                } else {
                                                                    phi_11843_ = true;
                                                                    break;
                                                                }
                                                                let _e4190_ = buf_l[_e4187_];
                                                                if _e3281_ {
                                                                } else {
                                                                    phi_11843_ = true;
                                                                    break;
                                                                }
                                                                let _e4191_ = buf_l[_e3259_];
                                                                buf_l[_e3259_] = (_e4191_ + _e4190_);
                                                                if _e4188_ {
                                                                } else {
                                                                    phi_11843_ = true;
                                                                    break;
                                                                }
                                                                let _e4194_ = buf_r[_e4187_];
                                                                if _e3281_ {
                                                                } else {
                                                                    phi_11843_ = true;
                                                                    break;
                                                                }
                                                                let _e4195_ = buf_r[_e3259_];
                                                                buf_r[_e3259_] = (_e4195_ + _e4194_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7448_ = (_e4184_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7448_ = u32();
                                                        }
                                                        let _e4200_ = phi_7448_;
                                                        phi_7447_ = _e4200_;
                                                        phi_11843_ = _e4136_;
                                                        if !(_e4185_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4203_ = phi_11843_;
                                                    if _e4203_ {
                                                        break;
                                                    }
                                                    let _e4204_ = buf_l[0];
                                                    let _e4205_ = bitcast<u32>(_e4204_);
                                                    let _e4206_ = (_e4205_ & 2139095040u);
                                                    if (_e4206_ == 2139095040u) {
                                                        phi_7508_ = true;
                                                    } else {
                                                        phi_7508_ = (_e4206_ == 0u);
                                                    }
                                                    let _e4210_ = phi_7508_;
                                                    let _e4213_ = buf_r[0];
                                                    let _e4214_ = bitcast<u32>(_e4213_);
                                                    let _e4215_ = (_e4214_ & 2139095040u);
                                                    if (_e4215_ == 2139095040u) {
                                                        phi_7526_ = true;
                                                    } else {
                                                        phi_7526_ = (_e4215_ == 0u);
                                                    }
                                                    let _e4219_ = phi_7526_;
                                                    workgroupBarrier();
                                                    let _e4224_ = bitcast<u32>(_e3245_[1].z);
                                                    let _e4225_ = (_e4224_ & 2139095040u);
                                                    if (_e4225_ == 2139095040u) {
                                                        phi_7545_ = true;
                                                    } else {
                                                        phi_7545_ = (_e4225_ == 0u);
                                                    }
                                                    let _e4229_ = phi_7545_;
                                                    let _e4232_ = bitcast<u32>(_e3245_[1].w);
                                                    let _e4233_ = (_e4232_ & 2139095040u);
                                                    if (_e4233_ == 2139095040u) {
                                                        phi_7561_ = true;
                                                    } else {
                                                        phi_7561_ = (_e4233_ == 0u);
                                                    }
                                                    let _e4237_ = phi_7561_;
                                                    let _e7133 = subgroupAdd(bitcast<f32>(select(_e4224_, 0u, _e4229_)));
                                                    let _e7137 = subgroupAdd(bitcast<f32>(select(_e4232_, 0u, _e4237_)));
                                                    if _e3281_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3259_] = select(0f, _e7133, _e3278_);
                                                    if _e3281_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3259_] = select(0f, _e7137, _e3278_);
                                                    workgroupBarrier();
                                                    phi_7588_ = 128u;
                                                    loop {
                                                        let _e4245_ = phi_7588_;
                                                        let _e4246_ = (_e4245_ > 0u);
                                                        if _e4246_ {
                                                            if (_e3259_ < _e4245_) {
                                                                let _e4248_ = (_e3259_ + _e4245_);
                                                                let _e4249_ = (_e4248_ < 320u);
                                                                if _e4249_ {
                                                                } else {
                                                                    phi_11858_ = true;
                                                                    break;
                                                                }
                                                                let _e4251_ = buf_l[_e4248_];
                                                                if _e3281_ {
                                                                } else {
                                                                    phi_11858_ = true;
                                                                    break;
                                                                }
                                                                let _e4252_ = buf_l[_e3259_];
                                                                buf_l[_e3259_] = (_e4252_ + _e4251_);
                                                                if _e4249_ {
                                                                } else {
                                                                    phi_11858_ = true;
                                                                    break;
                                                                }
                                                                let _e4255_ = buf_r[_e4248_];
                                                                if _e3281_ {
                                                                } else {
                                                                    phi_11858_ = true;
                                                                    break;
                                                                }
                                                                let _e4256_ = buf_r[_e3259_];
                                                                buf_r[_e3259_] = (_e4256_ + _e4255_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7589_ = (_e4245_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7589_ = u32();
                                                        }
                                                        let _e4261_ = phi_7589_;
                                                        phi_7588_ = _e4261_;
                                                        phi_11858_ = _e4203_;
                                                        if !(_e4246_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4264_ = phi_11858_;
                                                    if _e4264_ {
                                                        break;
                                                    }
                                                    let _e4265_ = buf_l[0];
                                                    let _e4266_ = bitcast<u32>(_e4265_);
                                                    let _e4267_ = (_e4266_ & 2139095040u);
                                                    if (_e4267_ == 2139095040u) {
                                                        phi_7649_ = true;
                                                    } else {
                                                        phi_7649_ = (_e4267_ == 0u);
                                                    }
                                                    let _e4271_ = phi_7649_;
                                                    let _e4274_ = buf_r[0];
                                                    let _e4275_ = bitcast<u32>(_e4274_);
                                                    let _e4276_ = (_e4275_ & 2139095040u);
                                                    if (_e4276_ == 2139095040u) {
                                                        phi_7667_ = true;
                                                    } else {
                                                        phi_7667_ = (_e4276_ == 0u);
                                                    }
                                                    let _e4280_ = phi_7667_;
                                                    workgroupBarrier();
                                                    if _e3386_ {
                                                        let _e4284_ = (_e4160_ < _e140_);
                                                        if _e4284_ {
                                                            if _e4284_ {
                                                            } else {
                                                                break;
                                                            }
                                                            weight_grads.member[_e4160_] = vec4<f32>(bitcast<f32>(select(_e4205_, 0u, _e4210_)), bitcast<f32>(select(_e4214_, 0u, _e4219_)), bitcast<f32>(select(_e4266_, 0u, _e4271_)), bitcast<f32>(select(_e4275_, 0u, _e4280_)));
                                                        }
                                                    }
                                                    let _e4288_ = (_e3255_ + 8u);
                                                    let _e4291_ = bitcast<u32>(_e3245_[2].x);
                                                    let _e4292_ = (_e4291_ & 2139095040u);
                                                    if (_e4292_ == 2139095040u) {
                                                        phi_7703_ = true;
                                                    } else {
                                                        phi_7703_ = (_e4292_ == 0u);
                                                    }
                                                    let _e4296_ = phi_7703_;
                                                    let _e4299_ = bitcast<u32>(_e3245_[2].y);
                                                    let _e4300_ = (_e4299_ & 2139095040u);
                                                    if (_e4300_ == 2139095040u) {
                                                        phi_7719_ = true;
                                                    } else {
                                                        phi_7719_ = (_e4300_ == 0u);
                                                    }
                                                    let _e4304_ = phi_7719_;
                                                    let _e7251 = subgroupAdd(bitcast<f32>(select(_e4291_, 0u, _e4296_)));
                                                    let _e7255 = subgroupAdd(bitcast<f32>(select(_e4299_, 0u, _e4304_)));
                                                    if _e3281_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3259_] = select(0f, _e7251, _e3278_);
                                                    if _e3281_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3259_] = select(0f, _e7255, _e3278_);
                                                    workgroupBarrier();
                                                    phi_7746_ = 128u;
                                                    loop {
                                                        let _e4312_ = phi_7746_;
                                                        let _e4313_ = (_e4312_ > 0u);
                                                        if _e4313_ {
                                                            if (_e3259_ < _e4312_) {
                                                                let _e4315_ = (_e3259_ + _e4312_);
                                                                let _e4316_ = (_e4315_ < 320u);
                                                                if _e4316_ {
                                                                } else {
                                                                    phi_11871_ = true;
                                                                    break;
                                                                }
                                                                let _e4318_ = buf_l[_e4315_];
                                                                if _e3281_ {
                                                                } else {
                                                                    phi_11871_ = true;
                                                                    break;
                                                                }
                                                                let _e4319_ = buf_l[_e3259_];
                                                                buf_l[_e3259_] = (_e4319_ + _e4318_);
                                                                if _e4316_ {
                                                                } else {
                                                                    phi_11871_ = true;
                                                                    break;
                                                                }
                                                                let _e4322_ = buf_r[_e4315_];
                                                                if _e3281_ {
                                                                } else {
                                                                    phi_11871_ = true;
                                                                    break;
                                                                }
                                                                let _e4323_ = buf_r[_e3259_];
                                                                buf_r[_e3259_] = (_e4323_ + _e4322_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7747_ = (_e4312_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7747_ = u32();
                                                        }
                                                        let _e4328_ = phi_7747_;
                                                        phi_7746_ = _e4328_;
                                                        phi_11871_ = _e4264_;
                                                        if !(_e4313_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4331_ = phi_11871_;
                                                    if _e4331_ {
                                                        break;
                                                    }
                                                    let _e4332_ = buf_l[0];
                                                    let _e4333_ = bitcast<u32>(_e4332_);
                                                    let _e4334_ = (_e4333_ & 2139095040u);
                                                    if (_e4334_ == 2139095040u) {
                                                        phi_7807_ = true;
                                                    } else {
                                                        phi_7807_ = (_e4334_ == 0u);
                                                    }
                                                    let _e4338_ = phi_7807_;
                                                    let _e4341_ = buf_r[0];
                                                    let _e4342_ = bitcast<u32>(_e4341_);
                                                    let _e4343_ = (_e4342_ & 2139095040u);
                                                    if (_e4343_ == 2139095040u) {
                                                        phi_7825_ = true;
                                                    } else {
                                                        phi_7825_ = (_e4343_ == 0u);
                                                    }
                                                    let _e4347_ = phi_7825_;
                                                    workgroupBarrier();
                                                    let _e4352_ = bitcast<u32>(_e3245_[2].z);
                                                    let _e4353_ = (_e4352_ & 2139095040u);
                                                    if (_e4353_ == 2139095040u) {
                                                        phi_7844_ = true;
                                                    } else {
                                                        phi_7844_ = (_e4353_ == 0u);
                                                    }
                                                    let _e4357_ = phi_7844_;
                                                    let _e4360_ = bitcast<u32>(_e3245_[2].w);
                                                    let _e4361_ = (_e4360_ & 2139095040u);
                                                    if (_e4361_ == 2139095040u) {
                                                        phi_7860_ = true;
                                                    } else {
                                                        phi_7860_ = (_e4361_ == 0u);
                                                    }
                                                    let _e4365_ = phi_7860_;
                                                    let _e7350 = subgroupAdd(bitcast<f32>(select(_e4352_, 0u, _e4357_)));
                                                    let _e7354 = subgroupAdd(bitcast<f32>(select(_e4360_, 0u, _e4365_)));
                                                    if _e3281_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3259_] = select(0f, _e7350, _e3278_);
                                                    if _e3281_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3259_] = select(0f, _e7354, _e3278_);
                                                    workgroupBarrier();
                                                    phi_7887_ = 128u;
                                                    loop {
                                                        let _e4373_ = phi_7887_;
                                                        let _e4374_ = (_e4373_ > 0u);
                                                        if _e4374_ {
                                                            if (_e3259_ < _e4373_) {
                                                                let _e4376_ = (_e3259_ + _e4373_);
                                                                let _e4377_ = (_e4376_ < 320u);
                                                                if _e4377_ {
                                                                } else {
                                                                    phi_11886_ = true;
                                                                    break;
                                                                }
                                                                let _e4379_ = buf_l[_e4376_];
                                                                if _e3281_ {
                                                                } else {
                                                                    phi_11886_ = true;
                                                                    break;
                                                                }
                                                                let _e4380_ = buf_l[_e3259_];
                                                                buf_l[_e3259_] = (_e4380_ + _e4379_);
                                                                if _e4377_ {
                                                                } else {
                                                                    phi_11886_ = true;
                                                                    break;
                                                                }
                                                                let _e4383_ = buf_r[_e4376_];
                                                                if _e3281_ {
                                                                } else {
                                                                    phi_11886_ = true;
                                                                    break;
                                                                }
                                                                let _e4384_ = buf_r[_e3259_];
                                                                buf_r[_e3259_] = (_e4384_ + _e4383_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7888_ = (_e4373_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7888_ = u32();
                                                        }
                                                        let _e4389_ = phi_7888_;
                                                        phi_7887_ = _e4389_;
                                                        phi_11886_ = _e4331_;
                                                        if !(_e4374_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4392_ = phi_11886_;
                                                    if _e4392_ {
                                                        break;
                                                    }
                                                    let _e4393_ = buf_l[0];
                                                    let _e4394_ = bitcast<u32>(_e4393_);
                                                    let _e4395_ = (_e4394_ & 2139095040u);
                                                    if (_e4395_ == 2139095040u) {
                                                        phi_7948_ = true;
                                                    } else {
                                                        phi_7948_ = (_e4395_ == 0u);
                                                    }
                                                    let _e4399_ = phi_7948_;
                                                    let _e4402_ = buf_r[0];
                                                    let _e4403_ = bitcast<u32>(_e4402_);
                                                    let _e4404_ = (_e4403_ & 2139095040u);
                                                    if (_e4404_ == 2139095040u) {
                                                        phi_7966_ = true;
                                                    } else {
                                                        phi_7966_ = (_e4404_ == 0u);
                                                    }
                                                    let _e4408_ = phi_7966_;
                                                    workgroupBarrier();
                                                    if _e3386_ {
                                                        let _e4412_ = (_e4288_ < _e140_);
                                                        if _e4412_ {
                                                            if _e4412_ {
                                                            } else {
                                                                break;
                                                            }
                                                            weight_grads.member[_e4288_] = vec4<f32>(bitcast<f32>(select(_e4333_, 0u, _e4338_)), bitcast<f32>(select(_e4342_, 0u, _e4347_)), bitcast<f32>(select(_e4394_, 0u, _e4399_)), bitcast<f32>(select(_e4403_, 0u, _e4408_)));
                                                        }
                                                    }
                                                    let _e4416_ = (_e3255_ + 9u);
                                                    let _e4419_ = bitcast<u32>(_e3243_[0].x);
                                                    let _e4420_ = (_e4419_ & 2139095040u);
                                                    if (_e4420_ == 2139095040u) {
                                                        phi_8002_ = true;
                                                    } else {
                                                        phi_8002_ = (_e4420_ == 0u);
                                                    }
                                                    let _e4424_ = phi_8002_;
                                                    let _e4427_ = bitcast<u32>(_e3243_[0].y);
                                                    let _e4428_ = (_e4427_ & 2139095040u);
                                                    if (_e4428_ == 2139095040u) {
                                                        phi_8018_ = true;
                                                    } else {
                                                        phi_8018_ = (_e4428_ == 0u);
                                                    }
                                                    let _e4432_ = phi_8018_;
                                                    let _e7468 = subgroupAdd(bitcast<f32>(select(_e4419_, 0u, _e4424_)));
                                                    let _e7472 = subgroupAdd(bitcast<f32>(select(_e4427_, 0u, _e4432_)));
                                                    if _e3281_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3259_] = select(0f, _e7468, _e3278_);
                                                    if _e3281_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3259_] = select(0f, _e7472, _e3278_);
                                                    workgroupBarrier();
                                                    phi_8045_ = 128u;
                                                    loop {
                                                        let _e4440_ = phi_8045_;
                                                        let _e4441_ = (_e4440_ > 0u);
                                                        if _e4441_ {
                                                            if (_e3259_ < _e4440_) {
                                                                let _e4443_ = (_e3259_ + _e4440_);
                                                                let _e4444_ = (_e4443_ < 320u);
                                                                if _e4444_ {
                                                                } else {
                                                                    phi_11899_ = true;
                                                                    break;
                                                                }
                                                                let _e4446_ = buf_l[_e4443_];
                                                                if _e3281_ {
                                                                } else {
                                                                    phi_11899_ = true;
                                                                    break;
                                                                }
                                                                let _e4447_ = buf_l[_e3259_];
                                                                buf_l[_e3259_] = (_e4447_ + _e4446_);
                                                                if _e4444_ {
                                                                } else {
                                                                    phi_11899_ = true;
                                                                    break;
                                                                }
                                                                let _e4450_ = buf_r[_e4443_];
                                                                if _e3281_ {
                                                                } else {
                                                                    phi_11899_ = true;
                                                                    break;
                                                                }
                                                                let _e4451_ = buf_r[_e3259_];
                                                                buf_r[_e3259_] = (_e4451_ + _e4450_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_8046_ = (_e4440_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_8046_ = u32();
                                                        }
                                                        let _e4456_ = phi_8046_;
                                                        phi_8045_ = _e4456_;
                                                        phi_11899_ = _e4392_;
                                                        if !(_e4441_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4459_ = phi_11899_;
                                                    if _e4459_ {
                                                        break;
                                                    }
                                                    let _e4460_ = buf_l[0];
                                                    let _e4461_ = bitcast<u32>(_e4460_);
                                                    let _e4462_ = (_e4461_ & 2139095040u);
                                                    if (_e4462_ == 2139095040u) {
                                                        phi_8106_ = true;
                                                    } else {
                                                        phi_8106_ = (_e4462_ == 0u);
                                                    }
                                                    let _e4466_ = phi_8106_;
                                                    let _e4469_ = buf_r[0];
                                                    let _e4470_ = bitcast<u32>(_e4469_);
                                                    let _e4471_ = (_e4470_ & 2139095040u);
                                                    if (_e4471_ == 2139095040u) {
                                                        phi_8124_ = true;
                                                    } else {
                                                        phi_8124_ = (_e4471_ == 0u);
                                                    }
                                                    let _e4475_ = phi_8124_;
                                                    workgroupBarrier();
                                                    let _e4480_ = bitcast<u32>(_e3243_[0].z);
                                                    let _e4481_ = (_e4480_ & 2139095040u);
                                                    if (_e4481_ == 2139095040u) {
                                                        phi_8143_ = true;
                                                    } else {
                                                        phi_8143_ = (_e4481_ == 0u);
                                                    }
                                                    let _e4485_ = phi_8143_;
                                                    let _e4488_ = bitcast<u32>(_e3243_[0].w);
                                                    let _e4489_ = (_e4488_ & 2139095040u);
                                                    if (_e4489_ == 2139095040u) {
                                                        phi_8159_ = true;
                                                    } else {
                                                        phi_8159_ = (_e4489_ == 0u);
                                                    }
                                                    let _e4493_ = phi_8159_;
                                                    let _e7567 = subgroupAdd(bitcast<f32>(select(_e4480_, 0u, _e4485_)));
                                                    let _e7571 = subgroupAdd(bitcast<f32>(select(_e4488_, 0u, _e4493_)));
                                                    if _e3281_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3259_] = select(0f, _e7567, _e3278_);
                                                    if _e3281_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3259_] = select(0f, _e7571, _e3278_);
                                                    workgroupBarrier();
                                                    phi_8186_ = 128u;
                                                    loop {
                                                        let _e4501_ = phi_8186_;
                                                        let _e4502_ = (_e4501_ > 0u);
                                                        if _e4502_ {
                                                            if (_e3259_ < _e4501_) {
                                                                let _e4504_ = (_e3259_ + _e4501_);
                                                                let _e4505_ = (_e4504_ < 320u);
                                                                if _e4505_ {
                                                                } else {
                                                                    phi_11914_ = true;
                                                                    break;
                                                                }
                                                                let _e4507_ = buf_l[_e4504_];
                                                                if _e3281_ {
                                                                } else {
                                                                    phi_11914_ = true;
                                                                    break;
                                                                }
                                                                let _e4508_ = buf_l[_e3259_];
                                                                buf_l[_e3259_] = (_e4508_ + _e4507_);
                                                                if _e4505_ {
                                                                } else {
                                                                    phi_11914_ = true;
                                                                    break;
                                                                }
                                                                let _e4511_ = buf_r[_e4504_];
                                                                if _e3281_ {
                                                                } else {
                                                                    phi_11914_ = true;
                                                                    break;
                                                                }
                                                                let _e4512_ = buf_r[_e3259_];
                                                                buf_r[_e3259_] = (_e4512_ + _e4511_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_8187_ = (_e4501_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_8187_ = u32();
                                                        }
                                                        let _e4517_ = phi_8187_;
                                                        phi_8186_ = _e4517_;
                                                        phi_11914_ = _e4459_;
                                                        if !(_e4502_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4520_ = phi_11914_;
                                                    if _e4520_ {
                                                        break;
                                                    }
                                                    let _e4521_ = buf_l[0];
                                                    let _e4522_ = bitcast<u32>(_e4521_);
                                                    let _e4523_ = (_e4522_ & 2139095040u);
                                                    if (_e4523_ == 2139095040u) {
                                                        phi_8247_ = true;
                                                    } else {
                                                        phi_8247_ = (_e4523_ == 0u);
                                                    }
                                                    let _e4527_ = phi_8247_;
                                                    let _e4530_ = buf_r[0];
                                                    let _e4531_ = bitcast<u32>(_e4530_);
                                                    let _e4532_ = (_e4531_ & 2139095040u);
                                                    if (_e4532_ == 2139095040u) {
                                                        phi_8265_ = true;
                                                    } else {
                                                        phi_8265_ = (_e4532_ == 0u);
                                                    }
                                                    let _e4536_ = phi_8265_;
                                                    workgroupBarrier();
                                                    if _e3386_ {
                                                        let _e4540_ = (_e4416_ < _e140_);
                                                        if _e4540_ {
                                                            if _e4540_ {
                                                            } else {
                                                                break;
                                                            }
                                                            weight_grads.member[_e4416_] = vec4<f32>(bitcast<f32>(select(_e4461_, 0u, _e4466_)), bitcast<f32>(select(_e4470_, 0u, _e4475_)), bitcast<f32>(select(_e4522_, 0u, _e4527_)), bitcast<f32>(select(_e4531_, 0u, _e4536_)));
                                                        }
                                                    }
                                                    let _e4544_ = (_e3255_ + 10u);
                                                    let _e4547_ = bitcast<u32>(_e3243_[1].x);
                                                    let _e4548_ = (_e4547_ & 2139095040u);
                                                    if (_e4548_ == 2139095040u) {
                                                        phi_8301_ = true;
                                                    } else {
                                                        phi_8301_ = (_e4548_ == 0u);
                                                    }
                                                    let _e4552_ = phi_8301_;
                                                    let _e4555_ = bitcast<u32>(_e3243_[1].y);
                                                    let _e4556_ = (_e4555_ & 2139095040u);
                                                    if (_e4556_ == 2139095040u) {
                                                        phi_8317_ = true;
                                                    } else {
                                                        phi_8317_ = (_e4556_ == 0u);
                                                    }
                                                    let _e4560_ = phi_8317_;
                                                    let _e7685 = subgroupAdd(bitcast<f32>(select(_e4547_, 0u, _e4552_)));
                                                    let _e7689 = subgroupAdd(bitcast<f32>(select(_e4555_, 0u, _e4560_)));
                                                    if _e3281_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3259_] = select(0f, _e7685, _e3278_);
                                                    if _e3281_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3259_] = select(0f, _e7689, _e3278_);
                                                    workgroupBarrier();
                                                    phi_8344_ = 128u;
                                                    loop {
                                                        let _e4568_ = phi_8344_;
                                                        let _e4569_ = (_e4568_ > 0u);
                                                        if _e4569_ {
                                                            if (_e3259_ < _e4568_) {
                                                                let _e4571_ = (_e3259_ + _e4568_);
                                                                let _e4572_ = (_e4571_ < 320u);
                                                                if _e4572_ {
                                                                } else {
                                                                    phi_11927_ = true;
                                                                    break;
                                                                }
                                                                let _e4574_ = buf_l[_e4571_];
                                                                if _e3281_ {
                                                                } else {
                                                                    phi_11927_ = true;
                                                                    break;
                                                                }
                                                                let _e4575_ = buf_l[_e3259_];
                                                                buf_l[_e3259_] = (_e4575_ + _e4574_);
                                                                if _e4572_ {
                                                                } else {
                                                                    phi_11927_ = true;
                                                                    break;
                                                                }
                                                                let _e4578_ = buf_r[_e4571_];
                                                                if _e3281_ {
                                                                } else {
                                                                    phi_11927_ = true;
                                                                    break;
                                                                }
                                                                let _e4579_ = buf_r[_e3259_];
                                                                buf_r[_e3259_] = (_e4579_ + _e4578_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_8345_ = (_e4568_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_8345_ = u32();
                                                        }
                                                        let _e4584_ = phi_8345_;
                                                        phi_8344_ = _e4584_;
                                                        phi_11927_ = _e4520_;
                                                        if !(_e4569_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4587_ = phi_11927_;
                                                    if _e4587_ {
                                                        break;
                                                    }
                                                    let _e4588_ = buf_l[0];
                                                    let _e4589_ = bitcast<u32>(_e4588_);
                                                    let _e4590_ = (_e4589_ & 2139095040u);
                                                    if (_e4590_ == 2139095040u) {
                                                        phi_8405_ = true;
                                                    } else {
                                                        phi_8405_ = (_e4590_ == 0u);
                                                    }
                                                    let _e4594_ = phi_8405_;
                                                    let _e4597_ = buf_r[0];
                                                    let _e4598_ = bitcast<u32>(_e4597_);
                                                    let _e4599_ = (_e4598_ & 2139095040u);
                                                    if (_e4599_ == 2139095040u) {
                                                        phi_8423_ = true;
                                                    } else {
                                                        phi_8423_ = (_e4599_ == 0u);
                                                    }
                                                    let _e4603_ = phi_8423_;
                                                    workgroupBarrier();
                                                    let _e4608_ = bitcast<u32>(_e3243_[1].z);
                                                    let _e4609_ = (_e4608_ & 2139095040u);
                                                    if (_e4609_ == 2139095040u) {
                                                        phi_8442_ = true;
                                                    } else {
                                                        phi_8442_ = (_e4609_ == 0u);
                                                    }
                                                    let _e4613_ = phi_8442_;
                                                    let _e4616_ = bitcast<u32>(_e3243_[1].w);
                                                    let _e4617_ = (_e4616_ & 2139095040u);
                                                    if (_e4617_ == 2139095040u) {
                                                        phi_8458_ = true;
                                                    } else {
                                                        phi_8458_ = (_e4617_ == 0u);
                                                    }
                                                    let _e4621_ = phi_8458_;
                                                    let _e7784 = subgroupAdd(bitcast<f32>(select(_e4608_, 0u, _e4613_)));
                                                    let _e7788 = subgroupAdd(bitcast<f32>(select(_e4616_, 0u, _e4621_)));
                                                    if _e3281_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3259_] = select(0f, _e7784, _e3278_);
                                                    if _e3281_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3259_] = select(0f, _e7788, _e3278_);
                                                    workgroupBarrier();
                                                    phi_8485_ = 128u;
                                                    loop {
                                                        let _e4629_ = phi_8485_;
                                                        let _e4630_ = (_e4629_ > 0u);
                                                        if _e4630_ {
                                                            if (_e3259_ < _e4629_) {
                                                                let _e4632_ = (_e3259_ + _e4629_);
                                                                let _e4633_ = (_e4632_ < 320u);
                                                                if _e4633_ {
                                                                } else {
                                                                    phi_11942_ = true;
                                                                    break;
                                                                }
                                                                let _e4635_ = buf_l[_e4632_];
                                                                if _e3281_ {
                                                                } else {
                                                                    phi_11942_ = true;
                                                                    break;
                                                                }
                                                                let _e4636_ = buf_l[_e3259_];
                                                                buf_l[_e3259_] = (_e4636_ + _e4635_);
                                                                if _e4633_ {
                                                                } else {
                                                                    phi_11942_ = true;
                                                                    break;
                                                                }
                                                                let _e4639_ = buf_r[_e4632_];
                                                                if _e3281_ {
                                                                } else {
                                                                    phi_11942_ = true;
                                                                    break;
                                                                }
                                                                let _e4640_ = buf_r[_e3259_];
                                                                buf_r[_e3259_] = (_e4640_ + _e4639_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_8486_ = (_e4629_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_8486_ = u32();
                                                        }
                                                        let _e4645_ = phi_8486_;
                                                        phi_8485_ = _e4645_;
                                                        phi_11942_ = _e4587_;
                                                        if !(_e4630_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4648_ = phi_11942_;
                                                    if _e4648_ {
                                                        break;
                                                    }
                                                    let _e4649_ = buf_l[0];
                                                    let _e4650_ = bitcast<u32>(_e4649_);
                                                    let _e4651_ = (_e4650_ & 2139095040u);
                                                    if (_e4651_ == 2139095040u) {
                                                        phi_8546_ = true;
                                                    } else {
                                                        phi_8546_ = (_e4651_ == 0u);
                                                    }
                                                    let _e4655_ = phi_8546_;
                                                    let _e4658_ = buf_r[0];
                                                    let _e4659_ = bitcast<u32>(_e4658_);
                                                    let _e4660_ = (_e4659_ & 2139095040u);
                                                    if (_e4660_ == 2139095040u) {
                                                        phi_8564_ = true;
                                                    } else {
                                                        phi_8564_ = (_e4660_ == 0u);
                                                    }
                                                    let _e4664_ = phi_8564_;
                                                    workgroupBarrier();
                                                    if _e3386_ {
                                                        let _e4668_ = (_e4544_ < _e140_);
                                                        if _e4668_ {
                                                            if _e4668_ {
                                                            } else {
                                                                break;
                                                            }
                                                            weight_grads.member[_e4544_] = vec4<f32>(bitcast<f32>(select(_e4589_, 0u, _e4594_)), bitcast<f32>(select(_e4598_, 0u, _e4603_)), bitcast<f32>(select(_e4650_, 0u, _e4655_)), bitcast<f32>(select(_e4659_, 0u, _e4664_)));
                                                        }
                                                    }
                                                    let _e4672_ = (_e3255_ + 11u);
                                                    let _e4675_ = bitcast<u32>(_e3243_[2].x);
                                                    let _e4676_ = (_e4675_ & 2139095040u);
                                                    if (_e4676_ == 2139095040u) {
                                                        phi_8600_ = true;
                                                    } else {
                                                        phi_8600_ = (_e4676_ == 0u);
                                                    }
                                                    let _e4680_ = phi_8600_;
                                                    let _e4683_ = bitcast<u32>(_e3243_[2].y);
                                                    let _e4684_ = (_e4683_ & 2139095040u);
                                                    if (_e4684_ == 2139095040u) {
                                                        phi_8616_ = true;
                                                    } else {
                                                        phi_8616_ = (_e4684_ == 0u);
                                                    }
                                                    let _e4688_ = phi_8616_;
                                                    let _e7902 = subgroupAdd(bitcast<f32>(select(_e4675_, 0u, _e4680_)));
                                                    let _e7906 = subgroupAdd(bitcast<f32>(select(_e4683_, 0u, _e4688_)));
                                                    if _e3281_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3259_] = select(0f, _e7902, _e3278_);
                                                    if _e3281_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3259_] = select(0f, _e7906, _e3278_);
                                                    workgroupBarrier();
                                                    phi_8643_ = 128u;
                                                    loop {
                                                        let _e4696_ = phi_8643_;
                                                        let _e4697_ = (_e4696_ > 0u);
                                                        if _e4697_ {
                                                            if (_e3259_ < _e4696_) {
                                                                let _e4699_ = (_e3259_ + _e4696_);
                                                                let _e4700_ = (_e4699_ < 320u);
                                                                if _e4700_ {
                                                                } else {
                                                                    phi_11955_ = true;
                                                                    break;
                                                                }
                                                                let _e4702_ = buf_l[_e4699_];
                                                                if _e3281_ {
                                                                } else {
                                                                    phi_11955_ = true;
                                                                    break;
                                                                }
                                                                let _e4703_ = buf_l[_e3259_];
                                                                buf_l[_e3259_] = (_e4703_ + _e4702_);
                                                                if _e4700_ {
                                                                } else {
                                                                    phi_11955_ = true;
                                                                    break;
                                                                }
                                                                let _e4706_ = buf_r[_e4699_];
                                                                if _e3281_ {
                                                                } else {
                                                                    phi_11955_ = true;
                                                                    break;
                                                                }
                                                                let _e4707_ = buf_r[_e3259_];
                                                                buf_r[_e3259_] = (_e4707_ + _e4706_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_8644_ = (_e4696_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_8644_ = u32();
                                                        }
                                                        let _e4712_ = phi_8644_;
                                                        phi_8643_ = _e4712_;
                                                        phi_11955_ = _e4648_;
                                                        if !(_e4697_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4715_ = phi_11955_;
                                                    if _e4715_ {
                                                        break;
                                                    }
                                                    let _e4716_ = buf_l[0];
                                                    let _e4717_ = bitcast<u32>(_e4716_);
                                                    let _e4718_ = (_e4717_ & 2139095040u);
                                                    if (_e4718_ == 2139095040u) {
                                                        phi_8704_ = true;
                                                    } else {
                                                        phi_8704_ = (_e4718_ == 0u);
                                                    }
                                                    let _e4722_ = phi_8704_;
                                                    let _e4725_ = buf_r[0];
                                                    let _e4726_ = bitcast<u32>(_e4725_);
                                                    let _e4727_ = (_e4726_ & 2139095040u);
                                                    if (_e4727_ == 2139095040u) {
                                                        phi_8722_ = true;
                                                    } else {
                                                        phi_8722_ = (_e4727_ == 0u);
                                                    }
                                                    let _e4731_ = phi_8722_;
                                                    workgroupBarrier();
                                                    let _e4736_ = bitcast<u32>(_e3243_[2].z);
                                                    let _e4737_ = (_e4736_ & 2139095040u);
                                                    if (_e4737_ == 2139095040u) {
                                                        phi_8741_ = true;
                                                    } else {
                                                        phi_8741_ = (_e4737_ == 0u);
                                                    }
                                                    let _e4741_ = phi_8741_;
                                                    let _e4744_ = bitcast<u32>(_e3243_[2].w);
                                                    let _e4745_ = (_e4744_ & 2139095040u);
                                                    if (_e4745_ == 2139095040u) {
                                                        phi_8757_ = true;
                                                    } else {
                                                        phi_8757_ = (_e4745_ == 0u);
                                                    }
                                                    let _e4749_ = phi_8757_;
                                                    let _e8001 = subgroupAdd(bitcast<f32>(select(_e4736_, 0u, _e4741_)));
                                                    let _e8005 = subgroupAdd(bitcast<f32>(select(_e4744_, 0u, _e4749_)));
                                                    if _e3281_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3259_] = select(0f, _e8001, _e3278_);
                                                    if _e3281_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3259_] = select(0f, _e8005, _e3278_);
                                                    workgroupBarrier();
                                                    phi_8784_ = 128u;
                                                    loop {
                                                        let _e4757_ = phi_8784_;
                                                        let _e4758_ = (_e4757_ > 0u);
                                                        if _e4758_ {
                                                            if (_e3259_ < _e4757_) {
                                                                let _e4760_ = (_e3259_ + _e4757_);
                                                                let _e4761_ = (_e4760_ < 320u);
                                                                if _e4761_ {
                                                                } else {
                                                                    phi_11970_ = true;
                                                                    break;
                                                                }
                                                                let _e4763_ = buf_l[_e4760_];
                                                                if _e3281_ {
                                                                } else {
                                                                    phi_11970_ = true;
                                                                    break;
                                                                }
                                                                let _e4764_ = buf_l[_e3259_];
                                                                buf_l[_e3259_] = (_e4764_ + _e4763_);
                                                                if _e4761_ {
                                                                } else {
                                                                    phi_11970_ = true;
                                                                    break;
                                                                }
                                                                let _e4767_ = buf_r[_e4760_];
                                                                if _e3281_ {
                                                                } else {
                                                                    phi_11970_ = true;
                                                                    break;
                                                                }
                                                                let _e4768_ = buf_r[_e3259_];
                                                                buf_r[_e3259_] = (_e4768_ + _e4767_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_8785_ = (_e4757_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_8785_ = u32();
                                                        }
                                                        let _e4773_ = phi_8785_;
                                                        phi_8784_ = _e4773_;
                                                        phi_11970_ = _e4715_;
                                                        if !(_e4758_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4776_ = phi_11970_;
                                                    if _e4776_ {
                                                        break;
                                                    }
                                                    let _e4777_ = buf_l[0];
                                                    let _e4778_ = bitcast<u32>(_e4777_);
                                                    let _e4779_ = (_e4778_ & 2139095040u);
                                                    if (_e4779_ == 2139095040u) {
                                                        phi_8845_ = true;
                                                    } else {
                                                        phi_8845_ = (_e4779_ == 0u);
                                                    }
                                                    let _e4783_ = phi_8845_;
                                                    let _e4786_ = buf_r[0];
                                                    let _e4787_ = bitcast<u32>(_e4786_);
                                                    let _e4788_ = (_e4787_ & 2139095040u);
                                                    if (_e4788_ == 2139095040u) {
                                                        phi_8863_ = true;
                                                    } else {
                                                        phi_8863_ = (_e4788_ == 0u);
                                                    }
                                                    let _e4792_ = phi_8863_;
                                                    workgroupBarrier();
                                                    if _e3386_ {
                                                        let _e4796_ = (_e4672_ < _e140_);
                                                        if _e4796_ {
                                                            if _e4796_ {
                                                            } else {
                                                                break;
                                                            }
                                                            weight_grads.member[_e4672_] = vec4<f32>(bitcast<f32>(select(_e4717_, 0u, _e4722_)), bitcast<f32>(select(_e4726_, 0u, _e4731_)), bitcast<f32>(select(_e4778_, 0u, _e4783_)), bitcast<f32>(select(_e4787_, 0u, _e4792_)));
                                                        }
                                                    }
                                                    phi_11992_ = _e4776_;
                                                }
                                                let _e4800_ = phi_11992_;
                                                let _e4801_ = bitcast<u32>(_e3241_);
                                                let _e4802_ = (_e4801_ & 2139095040u);
                                                if (_e4802_ == 2139095040u) {
                                                    phi_8895_ = true;
                                                } else {
                                                    phi_8895_ = (_e4802_ == 0u);
                                                }
                                                let _e4806_ = phi_8895_;
                                                let _e8105 = subgroupAdd(bitcast<f32>(select(_e4801_, 0u, _e4806_)));
                                                let _e8107 = subgroupAdd(0f);
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3259_] = select(0f, _e8105, _e3278_);
                                                if _e3281_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3259_] = select(0f, _e8107, _e3278_);
                                                workgroupBarrier();
                                                phi_8938_ = 128u;
                                                loop {
                                                    let _e4814_ = phi_8938_;
                                                    let _e4815_ = (_e4814_ > 0u);
                                                    if _e4815_ {
                                                        if (_e3259_ < _e4814_) {
                                                            let _e4817_ = (_e3259_ + _e4814_);
                                                            let _e4818_ = (_e4817_ < 320u);
                                                            if _e4818_ {
                                                            } else {
                                                                phi_11983_ = true;
                                                                break;
                                                            }
                                                            let _e4820_ = buf_l[_e4817_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11983_ = true;
                                                                break;
                                                            }
                                                            let _e4821_ = buf_l[_e3259_];
                                                            buf_l[_e3259_] = (_e4821_ + _e4820_);
                                                            if _e4818_ {
                                                            } else {
                                                                phi_11983_ = true;
                                                                break;
                                                            }
                                                            let _e4824_ = buf_r[_e4817_];
                                                            if _e3281_ {
                                                            } else {
                                                                phi_11983_ = true;
                                                                break;
                                                            }
                                                            let _e4825_ = buf_r[_e3259_];
                                                            buf_r[_e3259_] = (_e4825_ + _e4824_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_8939_ = (_e4814_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_8939_ = u32();
                                                    }
                                                    let _e4830_ = phi_8939_;
                                                    phi_8938_ = _e4830_;
                                                    phi_11983_ = _e4800_;
                                                    if !(_e4815_) {
                                                        break;
                                                    }
                                                }
                                                let _e4833_ = phi_11983_;
                                                if _e4833_ {
                                                    break;
                                                }
                                                let _e4834_ = buf_l[0];
                                                let _e4835_ = bitcast<u32>(_e4834_);
                                                let _e4836_ = (_e4835_ & 2139095040u);
                                                if (_e4836_ == 2139095040u) {
                                                    phi_8999_ = true;
                                                } else {
                                                    phi_8999_ = (_e4836_ == 0u);
                                                }
                                                let _e4840_ = phi_8999_;
                                                workgroupBarrier();
                                                if _e3386_ {
                                                    let _e4843_ = (_e3255_ + 12u);
                                                    let _e4845_ = (_e4843_ < _e140_);
                                                    if _e4845_ {
                                                        if _e4845_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e4843_] = vec4<f32>(bitcast<f32>(select(_e4835_, 0u, _e4840_)), 0f, 0f, 0f);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    if (_e161_ != 1u) {
                                    } else {
                                        let _e4851_ = uniforms.member.member_6_;
                                        let _e4853_ = ((_e4851_ & 1u) != 0u);
                                        let _e4856_ = uniforms.member.member_5_;
                                        let _e4857_ = (_e4856_ == 3u);
                                        let _e4858_ = select(1u, 2u, _e4857_);
                                        let _e4859_ = (_e4856_ != 0u);
                                        let _e4862_ = (_e124_.x * 256u);
                                        if (_e124_.z >= _e154_) {
                                        } else {
                                            if (_e4862_ >= _e145_) {
                                            } else {
                                                let _e4865_ = (_e4862_ + _e142_);
                                                if (_e4865_ >= _e145_) {
                                                    phi_11329_ = false;
                                                    phi_9713_ = type_21_(0f, 0f);
                                                } else {
                                                    let _e4867_ = select(6u, 3u, _e4853_);
                                                    phi_9073_ = 0u;
                                                    phi_9076_ = 0f;
                                                    phi_9078_ = 0f;
                                                    loop {
                                                        let _e4869_ = phi_9073_;
                                                        let _e4871_ = phi_9076_;
                                                        let _e4873_ = phi_9078_;
                                                        local_56_ = _e4873_;
                                                        local_57_ = _e4871_;
                                                        let _e4874_ = (_e4869_ < _e151_);
                                                        if _e4874_ {
                                                            let _e4876_ = ((_e124_.z * _e151_) + _e4869_);
                                                            let _e4877_ = (_e4876_ * 16u);
                                                            let _e4878_ = (_e4877_ + 12u);
                                                            let _e4879_ = (_e4878_ < _e132_);
                                                            if _e4879_ {
                                                                if _e4879_ {
                                                                } else {
                                                                    phi_11266_ = true;
                                                                    break;
                                                                }
                                                                let _e4882_ = readout_params.member[_e4878_];
                                                                phi_9101_ = _e4882_;
                                                            } else {
                                                                phi_9101_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4884_ = phi_9101_;
                                                            let _e4886_ = bitcast<u32>(_e4884_.x);
                                                            let _e4887_ = (_e4886_ & 2139095040u);
                                                            if (_e4887_ == 2139095040u) {
                                                                phi_9113_ = true;
                                                            } else {
                                                                phi_9113_ = (_e4887_ == 0u);
                                                            }
                                                            let _e4891_ = phi_9113_;
                                                            let _e4893_ = bitcast<f32>(select(_e4886_, 0u, _e4891_));
                                                            let _e4894_ = (_e4876_ * _e145_);
                                                            let _e4896_ = ((_e4894_ + _e4865_) * _e4867_);
                                                            let _e4897_ = (_e4896_ < _e130_);
                                                            if _e4897_ {
                                                                if _e4897_ {
                                                                } else {
                                                                    phi_11266_ = true;
                                                                    break;
                                                                }
                                                                let _e4900_ = l4_taps.member[_e4896_];
                                                                phi_9133_ = _e4900_;
                                                            } else {
                                                                phi_9133_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4902_ = phi_9133_;
                                                            let _e4903_ = (_e4896_ + 1u);
                                                            let _e4904_ = (_e4903_ < _e130_);
                                                            if _e4904_ {
                                                                if _e4904_ {
                                                                } else {
                                                                    phi_11266_ = true;
                                                                    break;
                                                                }
                                                                let _e4907_ = l4_taps.member[_e4903_];
                                                                phi_9146_ = _e4907_;
                                                            } else {
                                                                phi_9146_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4909_ = phi_9146_;
                                                            let _e4910_ = (_e4896_ + 2u);
                                                            let _e4911_ = (_e4910_ < _e130_);
                                                            if _e4911_ {
                                                                if _e4911_ {
                                                                } else {
                                                                    phi_11266_ = true;
                                                                    break;
                                                                }
                                                                let _e4914_ = l4_taps.member[_e4910_];
                                                                phi_9159_ = _e4914_;
                                                            } else {
                                                                phi_9159_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4916_ = phi_9159_;
                                                            let _e4917_ = (_e4877_ + 3u);
                                                            let _e4918_ = (_e4917_ < _e132_);
                                                            if _e4918_ {
                                                                if _e4918_ {
                                                                } else {
                                                                    phi_11266_ = true;
                                                                    break;
                                                                }
                                                                let _e4921_ = readout_params.member[_e4917_];
                                                                phi_9172_ = _e4921_;
                                                            } else {
                                                                phi_9172_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4923_ = phi_9172_;
                                                            let _e4924_ = (_e4877_ + 4u);
                                                            let _e4925_ = (_e4924_ < _e132_);
                                                            if _e4925_ {
                                                                if _e4925_ {
                                                                } else {
                                                                    phi_11266_ = true;
                                                                    break;
                                                                }
                                                                let _e4928_ = readout_params.member[_e4924_];
                                                                phi_9185_ = _e4928_;
                                                            } else {
                                                                phi_9185_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4930_ = phi_9185_;
                                                            let _e4931_ = (_e4877_ + 5u);
                                                            let _e4932_ = (_e4931_ < _e132_);
                                                            if _e4932_ {
                                                                if _e4932_ {
                                                                } else {
                                                                    phi_11266_ = true;
                                                                    break;
                                                                }
                                                                let _e4935_ = readout_params.member[_e4931_];
                                                                phi_9198_ = _e4935_;
                                                            } else {
                                                                phi_9198_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4937_ = phi_9198_;
                                                            let _e4985_ = (_e4865_ >= _e4858_);
                                                            if _e4985_ {
                                                                let _e4988_ = ((_e4894_ + (_e4865_ - _e4858_)) * _e4867_);
                                                                let _e4989_ = (_e4988_ < _e128_);
                                                                if _e4989_ {
                                                                    if _e4989_ {
                                                                    } else {
                                                                        phi_11266_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4992_ = l2_taps.member[_e4988_];
                                                                    phi_9265_ = _e4992_;
                                                                } else {
                                                                    phi_9265_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e4994_ = phi_9265_;
                                                                let _e4995_ = (_e4988_ + 1u);
                                                                let _e4996_ = (_e4995_ < _e128_);
                                                                if _e4996_ {
                                                                    if _e4996_ {
                                                                    } else {
                                                                        phi_11266_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4999_ = l2_taps.member[_e4995_];
                                                                    phi_9278_ = _e4999_;
                                                                } else {
                                                                    phi_9278_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5001_ = phi_9278_;
                                                                let _e5002_ = (_e4988_ + 2u);
                                                                let _e5003_ = (_e5002_ < _e128_);
                                                                if _e5003_ {
                                                                    if _e5003_ {
                                                                    } else {
                                                                        phi_11266_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5006_ = l2_taps.member[_e5002_];
                                                                    phi_9291_ = _e5006_;
                                                                } else {
                                                                    phi_9291_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5008_ = phi_9291_;
                                                                let _e5009_ = (_e4877_ < _e132_);
                                                                if _e5009_ {
                                                                    if _e5009_ {
                                                                    } else {
                                                                        phi_11266_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5012_ = readout_params.member[_e4877_];
                                                                    phi_9303_ = _e5012_;
                                                                } else {
                                                                    phi_9303_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5014_ = phi_9303_;
                                                                let _e5015_ = (_e4877_ + 1u);
                                                                let _e5016_ = (_e5015_ < _e132_);
                                                                if _e5016_ {
                                                                    if _e5016_ {
                                                                    } else {
                                                                        phi_11266_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5019_ = readout_params.member[_e5015_];
                                                                    phi_9316_ = _e5019_;
                                                                } else {
                                                                    phi_9316_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5021_ = phi_9316_;
                                                                let _e5022_ = (_e4877_ + 2u);
                                                                let _e5023_ = (_e5022_ < _e132_);
                                                                if _e5023_ {
                                                                    if _e5023_ {
                                                                    } else {
                                                                        phi_11266_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5026_ = readout_params.member[_e5022_];
                                                                    phi_9329_ = _e5026_;
                                                                } else {
                                                                    phi_9329_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5028_ = phi_9329_;
                                                                phi_9377_ = (((((_e4994_.x * _e5014_.x) + (_e5001_.x * _e5021_.x)) + (_e5008_.x * _e5028_.x)) + (((_e4994_.y * _e5014_.y) + (_e5001_.y * _e5021_.y)) + (_e5008_.y * _e5028_.y))) + ((((_e4994_.z * _e5014_.z) + (_e5001_.z * _e5021_.z)) + (_e5008_.z * _e5028_.z)) + (((_e4994_.w * _e5014_.w) + (_e5001_.w * _e5021_.w)) + (_e5008_.w * _e5028_.w))));
                                                            } else {
                                                                phi_9377_ = 0f;
                                                            }
                                                            let _e5077_ = phi_9377_;
                                                            let _e5080_ = bitcast<u32>((_e4893_ * (_e5077_ + (((((_e4902_.x * _e4923_.x) + (_e4909_.x * _e4930_.x)) + (_e4916_.x * _e4937_.x)) + (((_e4902_.y * _e4923_.y) + (_e4909_.y * _e4930_.y)) + (_e4916_.y * _e4937_.y))) + ((((_e4902_.z * _e4923_.z) + (_e4909_.z * _e4930_.z)) + (_e4916_.z * _e4937_.z)) + (((_e4902_.w * _e4923_.w) + (_e4909_.w * _e4930_.w)) + (_e4916_.w * _e4937_.w)))))));
                                                            let _e5081_ = (_e5080_ & 2139095040u);
                                                            if (_e5081_ == 2139095040u) {
                                                                phi_9390_ = true;
                                                            } else {
                                                                phi_9390_ = (_e5081_ == 0u);
                                                            }
                                                            let _e5085_ = phi_9390_;
                                                            if _e4853_ {
                                                                phi_9678_ = _e4871_;
                                                            } else {
                                                                let _e5089_ = (_e4896_ + 3u);
                                                                let _e5090_ = (_e5089_ < _e130_);
                                                                if _e5090_ {
                                                                    if _e5090_ {
                                                                    } else {
                                                                        phi_11266_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5093_ = l4_taps.member[_e5089_];
                                                                    phi_9412_ = _e5093_;
                                                                } else {
                                                                    phi_9412_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5095_ = phi_9412_;
                                                                let _e5096_ = (_e4896_ + 4u);
                                                                let _e5097_ = (_e5096_ < _e130_);
                                                                if _e5097_ {
                                                                    if _e5097_ {
                                                                    } else {
                                                                        phi_11266_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5100_ = l4_taps.member[_e5096_];
                                                                    phi_9425_ = _e5100_;
                                                                } else {
                                                                    phi_9425_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5102_ = phi_9425_;
                                                                let _e5103_ = (_e4896_ + 5u);
                                                                let _e5104_ = (_e5103_ < _e130_);
                                                                if _e5104_ {
                                                                    if _e5104_ {
                                                                    } else {
                                                                        phi_11266_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5107_ = l4_taps.member[_e5103_];
                                                                    phi_9438_ = _e5107_;
                                                                } else {
                                                                    phi_9438_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5109_ = phi_9438_;
                                                                let _e5110_ = (_e4877_ + 9u);
                                                                let _e5111_ = (_e5110_ < _e132_);
                                                                if _e5111_ {
                                                                    if _e5111_ {
                                                                    } else {
                                                                        phi_11266_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5114_ = readout_params.member[_e5110_];
                                                                    phi_9451_ = _e5114_;
                                                                } else {
                                                                    phi_9451_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5116_ = phi_9451_;
                                                                let _e5117_ = (_e4877_ + 10u);
                                                                let _e5118_ = (_e5117_ < _e132_);
                                                                if _e5118_ {
                                                                    if _e5118_ {
                                                                    } else {
                                                                        phi_11266_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5121_ = readout_params.member[_e5117_];
                                                                    phi_9464_ = _e5121_;
                                                                } else {
                                                                    phi_9464_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5123_ = phi_9464_;
                                                                let _e5124_ = (_e4877_ + 11u);
                                                                let _e5125_ = (_e5124_ < _e132_);
                                                                if _e5125_ {
                                                                    if _e5125_ {
                                                                    } else {
                                                                        phi_11266_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5128_ = readout_params.member[_e5124_];
                                                                    phi_9477_ = _e5128_;
                                                                } else {
                                                                    phi_9477_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5130_ = phi_9477_;
                                                                if _e4985_ {
                                                                    let _e5180_ = ((_e4894_ + (_e4865_ - _e4858_)) * _e4867_);
                                                                    let _e5181_ = (_e5180_ + 3u);
                                                                    let _e5182_ = (_e5181_ < _e128_);
                                                                    if _e5182_ {
                                                                        if _e5182_ {
                                                                        } else {
                                                                            phi_11266_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5185_ = l2_taps.member[_e5181_];
                                                                        phi_9545_ = _e5185_;
                                                                    } else {
                                                                        phi_9545_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e5187_ = phi_9545_;
                                                                    let _e5188_ = (_e5180_ + 4u);
                                                                    let _e5189_ = (_e5188_ < _e128_);
                                                                    if _e5189_ {
                                                                        if _e5189_ {
                                                                        } else {
                                                                            phi_11266_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5192_ = l2_taps.member[_e5188_];
                                                                        phi_9558_ = _e5192_;
                                                                    } else {
                                                                        phi_9558_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e5194_ = phi_9558_;
                                                                    let _e5195_ = (_e5180_ + 5u);
                                                                    let _e5196_ = (_e5195_ < _e128_);
                                                                    if _e5196_ {
                                                                        if _e5196_ {
                                                                        } else {
                                                                            phi_11266_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5199_ = l2_taps.member[_e5195_];
                                                                        phi_9571_ = _e5199_;
                                                                    } else {
                                                                        phi_9571_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e5201_ = phi_9571_;
                                                                    let _e5202_ = (_e4877_ + 6u);
                                                                    let _e5203_ = (_e5202_ < _e132_);
                                                                    if _e5203_ {
                                                                        if _e5203_ {
                                                                        } else {
                                                                            phi_11266_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5206_ = readout_params.member[_e5202_];
                                                                        phi_9584_ = _e5206_;
                                                                    } else {
                                                                        phi_9584_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e5208_ = phi_9584_;
                                                                    let _e5209_ = (_e4877_ + 7u);
                                                                    let _e5210_ = (_e5209_ < _e132_);
                                                                    if _e5210_ {
                                                                        if _e5210_ {
                                                                        } else {
                                                                            phi_11266_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5213_ = readout_params.member[_e5209_];
                                                                        phi_9597_ = _e5213_;
                                                                    } else {
                                                                        phi_9597_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e5215_ = phi_9597_;
                                                                    let _e5216_ = (_e4877_ + 8u);
                                                                    let _e5217_ = (_e5216_ < _e132_);
                                                                    if _e5217_ {
                                                                        if _e5217_ {
                                                                        } else {
                                                                            phi_11266_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5220_ = readout_params.member[_e5216_];
                                                                        phi_9610_ = _e5220_;
                                                                    } else {
                                                                        phi_9610_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e5222_ = phi_9610_;
                                                                    phi_9658_ = (((((_e5187_.x * _e5208_.x) + (_e5194_.x * _e5215_.x)) + (_e5201_.x * _e5222_.x)) + (((_e5187_.y * _e5208_.y) + (_e5194_.y * _e5215_.y)) + (_e5201_.y * _e5222_.y))) + ((((_e5187_.z * _e5208_.z) + (_e5194_.z * _e5215_.z)) + (_e5201_.z * _e5222_.z)) + (((_e5187_.w * _e5208_.w) + (_e5194_.w * _e5215_.w)) + (_e5201_.w * _e5222_.w))));
                                                                } else {
                                                                    phi_9658_ = 0f;
                                                                }
                                                                let _e5271_ = phi_9658_;
                                                                let _e5274_ = bitcast<u32>((_e4893_ * (_e5271_ + (((((_e5095_.x * _e5116_.x) + (_e5102_.x * _e5123_.x)) + (_e5109_.x * _e5130_.x)) + (((_e5095_.y * _e5116_.y) + (_e5102_.y * _e5123_.y)) + (_e5109_.y * _e5130_.y))) + ((((_e5095_.z * _e5116_.z) + (_e5102_.z * _e5123_.z)) + (_e5109_.z * _e5130_.z)) + (((_e5095_.w * _e5116_.w) + (_e5102_.w * _e5123_.w)) + (_e5109_.w * _e5130_.w)))))));
                                                                let _e5275_ = (_e5274_ & 2139095040u);
                                                                if (_e5275_ == 2139095040u) {
                                                                    phi_9671_ = true;
                                                                } else {
                                                                    phi_9671_ = (_e5275_ == 0u);
                                                                }
                                                                let _e5279_ = phi_9671_;
                                                                phi_9678_ = (_e4871_ + bitcast<f32>(select(_e5274_, 0u, _e5279_)));
                                                            }
                                                            let _e5284_ = phi_9678_;
                                                            phi_9074_ = (_e4869_ + 1u);
                                                            phi_9077_ = _e5284_;
                                                            phi_9079_ = (_e4873_ + bitcast<f32>(select(_e5080_, 0u, _e5085_)));
                                                        } else {
                                                            phi_9074_ = u32();
                                                            phi_9077_ = f32();
                                                            phi_9079_ = f32();
                                                        }
                                                        let _e5287_ = phi_9074_;
                                                        let _e5289_ = phi_9077_;
                                                        let _e5291_ = phi_9079_;
                                                        phi_9073_ = _e5287_;
                                                        phi_9076_ = _e5289_;
                                                        phi_9078_ = _e5291_;
                                                        phi_11266_ = false;
                                                        if !(_e4874_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e5294_ = phi_11266_;
                                                    if _e5294_ {
                                                        break;
                                                    }
                                                    let _e5296_ = local_56_;
                                                    let _e5297_ = bitcast<u32>(_e5296_);
                                                    let _e5298_ = (_e5297_ & 2139095040u);
                                                    if (_e5298_ == 2139095040u) {
                                                        phi_9690_ = true;
                                                    } else {
                                                        phi_9690_ = (_e5298_ == 0u);
                                                    }
                                                    let _e5302_ = phi_9690_;
                                                    let _e5306_ = local_57_;
                                                    let _e5307_ = bitcast<u32>(_e5306_);
                                                    let _e5308_ = (_e5307_ & 2139095040u);
                                                    if (_e5308_ == 2139095040u) {
                                                        phi_9706_ = true;
                                                    } else {
                                                        phi_9706_ = (_e5308_ == 0u);
                                                    }
                                                    let _e5312_ = phi_9706_;
                                                    phi_11329_ = _e5294_;
                                                    phi_9713_ = type_21_(bitcast<f32>(select(_e5297_, 0u, _e5302_)), bitcast<f32>(select(_e5307_, 0u, _e5312_)));
                                                }
                                                let _e5317_ = phi_11329_;
                                                let _e5319_ = phi_9713_;
                                                let _e5322_ = (64u + _e142_);
                                                let _e5323_ = (_e5322_ < 320u);
                                                if _e5323_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e5322_] = _e5319_.member;
                                                if _e4853_ {
                                                } else {
                                                    if _e5323_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e5322_] = _e5319_.member_1_;
                                                }
                                                if _e4859_ {
                                                    if (_e142_ < 64u) {
                                                        if (_e4865_ >= 64u) {
                                                            let _e5328_ = (_e4865_ - 64u);
                                                            if (_e5328_ >= _e145_) {
                                                                phi_11356_ = _e5317_;
                                                                phi_10397_ = type_21_(0f, 0f);
                                                            } else {
                                                                let _e5330_ = select(6u, 3u, _e4853_);
                                                                phi_9757_ = 0u;
                                                                phi_9760_ = 0f;
                                                                phi_9762_ = 0f;
                                                                loop {
                                                                    let _e5332_ = phi_9757_;
                                                                    let _e5334_ = phi_9760_;
                                                                    let _e5336_ = phi_9762_;
                                                                    local_58_ = _e5336_;
                                                                    local_59_ = _e5334_;
                                                                    let _e5337_ = (_e5332_ < _e151_);
                                                                    if _e5337_ {
                                                                        let _e5339_ = ((_e124_.z * _e151_) + _e5332_);
                                                                        let _e5340_ = (_e5339_ * 16u);
                                                                        let _e5341_ = (_e5340_ + 12u);
                                                                        let _e5342_ = (_e5341_ < _e132_);
                                                                        if _e5342_ {
                                                                            if _e5342_ {
                                                                            } else {
                                                                                phi_11305_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5345_ = readout_params.member[_e5341_];
                                                                            phi_9785_ = _e5345_;
                                                                        } else {
                                                                            phi_9785_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5347_ = phi_9785_;
                                                                        let _e5349_ = bitcast<u32>(_e5347_.x);
                                                                        let _e5350_ = (_e5349_ & 2139095040u);
                                                                        if (_e5350_ == 2139095040u) {
                                                                            phi_9797_ = true;
                                                                        } else {
                                                                            phi_9797_ = (_e5350_ == 0u);
                                                                        }
                                                                        let _e5354_ = phi_9797_;
                                                                        let _e5356_ = bitcast<f32>(select(_e5349_, 0u, _e5354_));
                                                                        let _e5357_ = (_e5339_ * _e145_);
                                                                        let _e5359_ = ((_e5357_ + _e5328_) * _e5330_);
                                                                        let _e5360_ = (_e5359_ < _e130_);
                                                                        if _e5360_ {
                                                                            if _e5360_ {
                                                                            } else {
                                                                                phi_11305_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5363_ = l4_taps.member[_e5359_];
                                                                            phi_9817_ = _e5363_;
                                                                        } else {
                                                                            phi_9817_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5365_ = phi_9817_;
                                                                        let _e5366_ = (_e5359_ + 1u);
                                                                        let _e5367_ = (_e5366_ < _e130_);
                                                                        if _e5367_ {
                                                                            if _e5367_ {
                                                                            } else {
                                                                                phi_11305_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5370_ = l4_taps.member[_e5366_];
                                                                            phi_9830_ = _e5370_;
                                                                        } else {
                                                                            phi_9830_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5372_ = phi_9830_;
                                                                        let _e5373_ = (_e5359_ + 2u);
                                                                        let _e5374_ = (_e5373_ < _e130_);
                                                                        if _e5374_ {
                                                                            if _e5374_ {
                                                                            } else {
                                                                                phi_11305_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5377_ = l4_taps.member[_e5373_];
                                                                            phi_9843_ = _e5377_;
                                                                        } else {
                                                                            phi_9843_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5379_ = phi_9843_;
                                                                        let _e5380_ = (_e5340_ + 3u);
                                                                        let _e5381_ = (_e5380_ < _e132_);
                                                                        if _e5381_ {
                                                                            if _e5381_ {
                                                                            } else {
                                                                                phi_11305_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5384_ = readout_params.member[_e5380_];
                                                                            phi_9856_ = _e5384_;
                                                                        } else {
                                                                            phi_9856_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5386_ = phi_9856_;
                                                                        let _e5387_ = (_e5340_ + 4u);
                                                                        let _e5388_ = (_e5387_ < _e132_);
                                                                        if _e5388_ {
                                                                            if _e5388_ {
                                                                            } else {
                                                                                phi_11305_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5391_ = readout_params.member[_e5387_];
                                                                            phi_9869_ = _e5391_;
                                                                        } else {
                                                                            phi_9869_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5393_ = phi_9869_;
                                                                        let _e5394_ = (_e5340_ + 5u);
                                                                        let _e5395_ = (_e5394_ < _e132_);
                                                                        if _e5395_ {
                                                                            if _e5395_ {
                                                                            } else {
                                                                                phi_11305_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5398_ = readout_params.member[_e5394_];
                                                                            phi_9882_ = _e5398_;
                                                                        } else {
                                                                            phi_9882_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5400_ = phi_9882_;
                                                                        let _e5448_ = (_e5328_ >= _e4858_);
                                                                        if _e5448_ {
                                                                            let _e5451_ = ((_e5357_ + (_e5328_ - _e4858_)) * _e5330_);
                                                                            let _e5452_ = (_e5451_ < _e128_);
                                                                            if _e5452_ {
                                                                                if _e5452_ {
                                                                                } else {
                                                                                    phi_11305_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5455_ = l2_taps.member[_e5451_];
                                                                                phi_9949_ = _e5455_;
                                                                            } else {
                                                                                phi_9949_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5457_ = phi_9949_;
                                                                            let _e5458_ = (_e5451_ + 1u);
                                                                            let _e5459_ = (_e5458_ < _e128_);
                                                                            if _e5459_ {
                                                                                if _e5459_ {
                                                                                } else {
                                                                                    phi_11305_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5462_ = l2_taps.member[_e5458_];
                                                                                phi_9962_ = _e5462_;
                                                                            } else {
                                                                                phi_9962_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5464_ = phi_9962_;
                                                                            let _e5465_ = (_e5451_ + 2u);
                                                                            let _e5466_ = (_e5465_ < _e128_);
                                                                            if _e5466_ {
                                                                                if _e5466_ {
                                                                                } else {
                                                                                    phi_11305_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5469_ = l2_taps.member[_e5465_];
                                                                                phi_9975_ = _e5469_;
                                                                            } else {
                                                                                phi_9975_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5471_ = phi_9975_;
                                                                            let _e5472_ = (_e5340_ < _e132_);
                                                                            if _e5472_ {
                                                                                if _e5472_ {
                                                                                } else {
                                                                                    phi_11305_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5475_ = readout_params.member[_e5340_];
                                                                                phi_9987_ = _e5475_;
                                                                            } else {
                                                                                phi_9987_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5477_ = phi_9987_;
                                                                            let _e5478_ = (_e5340_ + 1u);
                                                                            let _e5479_ = (_e5478_ < _e132_);
                                                                            if _e5479_ {
                                                                                if _e5479_ {
                                                                                } else {
                                                                                    phi_11305_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5482_ = readout_params.member[_e5478_];
                                                                                phi_10000_ = _e5482_;
                                                                            } else {
                                                                                phi_10000_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5484_ = phi_10000_;
                                                                            let _e5485_ = (_e5340_ + 2u);
                                                                            let _e5486_ = (_e5485_ < _e132_);
                                                                            if _e5486_ {
                                                                                if _e5486_ {
                                                                                } else {
                                                                                    phi_11305_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5489_ = readout_params.member[_e5485_];
                                                                                phi_10013_ = _e5489_;
                                                                            } else {
                                                                                phi_10013_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5491_ = phi_10013_;
                                                                            phi_10061_ = (((((_e5457_.x * _e5477_.x) + (_e5464_.x * _e5484_.x)) + (_e5471_.x * _e5491_.x)) + (((_e5457_.y * _e5477_.y) + (_e5464_.y * _e5484_.y)) + (_e5471_.y * _e5491_.y))) + ((((_e5457_.z * _e5477_.z) + (_e5464_.z * _e5484_.z)) + (_e5471_.z * _e5491_.z)) + (((_e5457_.w * _e5477_.w) + (_e5464_.w * _e5484_.w)) + (_e5471_.w * _e5491_.w))));
                                                                        } else {
                                                                            phi_10061_ = 0f;
                                                                        }
                                                                        let _e5540_ = phi_10061_;
                                                                        let _e5543_ = bitcast<u32>((_e5356_ * (_e5540_ + (((((_e5365_.x * _e5386_.x) + (_e5372_.x * _e5393_.x)) + (_e5379_.x * _e5400_.x)) + (((_e5365_.y * _e5386_.y) + (_e5372_.y * _e5393_.y)) + (_e5379_.y * _e5400_.y))) + ((((_e5365_.z * _e5386_.z) + (_e5372_.z * _e5393_.z)) + (_e5379_.z * _e5400_.z)) + (((_e5365_.w * _e5386_.w) + (_e5372_.w * _e5393_.w)) + (_e5379_.w * _e5400_.w)))))));
                                                                        let _e5544_ = (_e5543_ & 2139095040u);
                                                                        if (_e5544_ == 2139095040u) {
                                                                            phi_10074_ = true;
                                                                        } else {
                                                                            phi_10074_ = (_e5544_ == 0u);
                                                                        }
                                                                        let _e5548_ = phi_10074_;
                                                                        if _e4853_ {
                                                                            phi_10362_ = _e5334_;
                                                                        } else {
                                                                            let _e5552_ = (_e5359_ + 3u);
                                                                            let _e5553_ = (_e5552_ < _e130_);
                                                                            if _e5553_ {
                                                                                if _e5553_ {
                                                                                } else {
                                                                                    phi_11305_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5556_ = l4_taps.member[_e5552_];
                                                                                phi_10096_ = _e5556_;
                                                                            } else {
                                                                                phi_10096_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5558_ = phi_10096_;
                                                                            let _e5559_ = (_e5359_ + 4u);
                                                                            let _e5560_ = (_e5559_ < _e130_);
                                                                            if _e5560_ {
                                                                                if _e5560_ {
                                                                                } else {
                                                                                    phi_11305_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5563_ = l4_taps.member[_e5559_];
                                                                                phi_10109_ = _e5563_;
                                                                            } else {
                                                                                phi_10109_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5565_ = phi_10109_;
                                                                            let _e5566_ = (_e5359_ + 5u);
                                                                            let _e5567_ = (_e5566_ < _e130_);
                                                                            if _e5567_ {
                                                                                if _e5567_ {
                                                                                } else {
                                                                                    phi_11305_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5570_ = l4_taps.member[_e5566_];
                                                                                phi_10122_ = _e5570_;
                                                                            } else {
                                                                                phi_10122_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5572_ = phi_10122_;
                                                                            let _e5573_ = (_e5340_ + 9u);
                                                                            let _e5574_ = (_e5573_ < _e132_);
                                                                            if _e5574_ {
                                                                                if _e5574_ {
                                                                                } else {
                                                                                    phi_11305_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5577_ = readout_params.member[_e5573_];
                                                                                phi_10135_ = _e5577_;
                                                                            } else {
                                                                                phi_10135_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5579_ = phi_10135_;
                                                                            let _e5580_ = (_e5340_ + 10u);
                                                                            let _e5581_ = (_e5580_ < _e132_);
                                                                            if _e5581_ {
                                                                                if _e5581_ {
                                                                                } else {
                                                                                    phi_11305_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5584_ = readout_params.member[_e5580_];
                                                                                phi_10148_ = _e5584_;
                                                                            } else {
                                                                                phi_10148_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5586_ = phi_10148_;
                                                                            let _e5587_ = (_e5340_ + 11u);
                                                                            let _e5588_ = (_e5587_ < _e132_);
                                                                            if _e5588_ {
                                                                                if _e5588_ {
                                                                                } else {
                                                                                    phi_11305_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5591_ = readout_params.member[_e5587_];
                                                                                phi_10161_ = _e5591_;
                                                                            } else {
                                                                                phi_10161_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5593_ = phi_10161_;
                                                                            if _e5448_ {
                                                                                let _e5643_ = ((_e5357_ + (_e5328_ - _e4858_)) * _e5330_);
                                                                                let _e5644_ = (_e5643_ + 3u);
                                                                                let _e5645_ = (_e5644_ < _e128_);
                                                                                if _e5645_ {
                                                                                    if _e5645_ {
                                                                                    } else {
                                                                                        phi_11305_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5648_ = l2_taps.member[_e5644_];
                                                                                    phi_10229_ = _e5648_;
                                                                                } else {
                                                                                    phi_10229_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e5650_ = phi_10229_;
                                                                                let _e5651_ = (_e5643_ + 4u);
                                                                                let _e5652_ = (_e5651_ < _e128_);
                                                                                if _e5652_ {
                                                                                    if _e5652_ {
                                                                                    } else {
                                                                                        phi_11305_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5655_ = l2_taps.member[_e5651_];
                                                                                    phi_10242_ = _e5655_;
                                                                                } else {
                                                                                    phi_10242_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e5657_ = phi_10242_;
                                                                                let _e5658_ = (_e5643_ + 5u);
                                                                                let _e5659_ = (_e5658_ < _e128_);
                                                                                if _e5659_ {
                                                                                    if _e5659_ {
                                                                                    } else {
                                                                                        phi_11305_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5662_ = l2_taps.member[_e5658_];
                                                                                    phi_10255_ = _e5662_;
                                                                                } else {
                                                                                    phi_10255_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e5664_ = phi_10255_;
                                                                                let _e5665_ = (_e5340_ + 6u);
                                                                                let _e5666_ = (_e5665_ < _e132_);
                                                                                if _e5666_ {
                                                                                    if _e5666_ {
                                                                                    } else {
                                                                                        phi_11305_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5669_ = readout_params.member[_e5665_];
                                                                                    phi_10268_ = _e5669_;
                                                                                } else {
                                                                                    phi_10268_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e5671_ = phi_10268_;
                                                                                let _e5672_ = (_e5340_ + 7u);
                                                                                let _e5673_ = (_e5672_ < _e132_);
                                                                                if _e5673_ {
                                                                                    if _e5673_ {
                                                                                    } else {
                                                                                        phi_11305_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5676_ = readout_params.member[_e5672_];
                                                                                    phi_10281_ = _e5676_;
                                                                                } else {
                                                                                    phi_10281_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e5678_ = phi_10281_;
                                                                                let _e5679_ = (_e5340_ + 8u);
                                                                                let _e5680_ = (_e5679_ < _e132_);
                                                                                if _e5680_ {
                                                                                    if _e5680_ {
                                                                                    } else {
                                                                                        phi_11305_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5683_ = readout_params.member[_e5679_];
                                                                                    phi_10294_ = _e5683_;
                                                                                } else {
                                                                                    phi_10294_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e5685_ = phi_10294_;
                                                                                phi_10342_ = (((((_e5650_.x * _e5671_.x) + (_e5657_.x * _e5678_.x)) + (_e5664_.x * _e5685_.x)) + (((_e5650_.y * _e5671_.y) + (_e5657_.y * _e5678_.y)) + (_e5664_.y * _e5685_.y))) + ((((_e5650_.z * _e5671_.z) + (_e5657_.z * _e5678_.z)) + (_e5664_.z * _e5685_.z)) + (((_e5650_.w * _e5671_.w) + (_e5657_.w * _e5678_.w)) + (_e5664_.w * _e5685_.w))));
                                                                            } else {
                                                                                phi_10342_ = 0f;
                                                                            }
                                                                            let _e5734_ = phi_10342_;
                                                                            let _e5737_ = bitcast<u32>((_e5356_ * (_e5734_ + (((((_e5558_.x * _e5579_.x) + (_e5565_.x * _e5586_.x)) + (_e5572_.x * _e5593_.x)) + (((_e5558_.y * _e5579_.y) + (_e5565_.y * _e5586_.y)) + (_e5572_.y * _e5593_.y))) + ((((_e5558_.z * _e5579_.z) + (_e5565_.z * _e5586_.z)) + (_e5572_.z * _e5593_.z)) + (((_e5558_.w * _e5579_.w) + (_e5565_.w * _e5586_.w)) + (_e5572_.w * _e5593_.w)))))));
                                                                            let _e5738_ = (_e5737_ & 2139095040u);
                                                                            if (_e5738_ == 2139095040u) {
                                                                                phi_10355_ = true;
                                                                            } else {
                                                                                phi_10355_ = (_e5738_ == 0u);
                                                                            }
                                                                            let _e5742_ = phi_10355_;
                                                                            phi_10362_ = (_e5334_ + bitcast<f32>(select(_e5737_, 0u, _e5742_)));
                                                                        }
                                                                        let _e5747_ = phi_10362_;
                                                                        phi_9758_ = (_e5332_ + 1u);
                                                                        phi_9761_ = _e5747_;
                                                                        phi_9763_ = (_e5336_ + bitcast<f32>(select(_e5543_, 0u, _e5548_)));
                                                                    } else {
                                                                        phi_9758_ = u32();
                                                                        phi_9761_ = f32();
                                                                        phi_9763_ = f32();
                                                                    }
                                                                    let _e5750_ = phi_9758_;
                                                                    let _e5752_ = phi_9761_;
                                                                    let _e5754_ = phi_9763_;
                                                                    phi_9757_ = _e5750_;
                                                                    phi_9760_ = _e5752_;
                                                                    phi_9762_ = _e5754_;
                                                                    phi_11305_ = _e5317_;
                                                                    if !(_e5337_) {
                                                                        break;
                                                                    }
                                                                }
                                                                let _e5757_ = phi_11305_;
                                                                if _e5757_ {
                                                                    break;
                                                                }
                                                                let _e5759_ = local_58_;
                                                                let _e5760_ = bitcast<u32>(_e5759_);
                                                                let _e5761_ = (_e5760_ & 2139095040u);
                                                                if (_e5761_ == 2139095040u) {
                                                                    phi_10374_ = true;
                                                                } else {
                                                                    phi_10374_ = (_e5761_ == 0u);
                                                                }
                                                                let _e5765_ = phi_10374_;
                                                                let _e5769_ = local_59_;
                                                                let _e5770_ = bitcast<u32>(_e5769_);
                                                                let _e5771_ = (_e5770_ & 2139095040u);
                                                                if (_e5771_ == 2139095040u) {
                                                                    phi_10390_ = true;
                                                                } else {
                                                                    phi_10390_ = (_e5771_ == 0u);
                                                                }
                                                                let _e5775_ = phi_10390_;
                                                                phi_11356_ = _e5757_;
                                                                phi_10397_ = type_21_(bitcast<f32>(select(_e5760_, 0u, _e5765_)), bitcast<f32>(select(_e5770_, 0u, _e5775_)));
                                                            }
                                                            let _e5780_ = phi_11356_;
                                                            let _e5782_ = phi_10397_;
                                                            phi_11355_ = _e5780_;
                                                            phi_10402_ = _e5782_;
                                                        } else {
                                                            phi_11355_ = _e5317_;
                                                            phi_10402_ = type_21_(0f, 0f);
                                                        }
                                                        let _e5784_ = phi_11355_;
                                                        let _e5786_ = phi_10402_;
                                                        let _e5789_ = (_e142_ < 320u);
                                                        if _e5789_ {
                                                        } else {
                                                            break;
                                                        }
                                                        buf_l[_e142_] = _e5786_.member;
                                                        if _e4853_ {
                                                        } else {
                                                            if _e5789_ {
                                                            } else {
                                                                break;
                                                            }
                                                            buf_r[_e142_] = _e5786_.member_1_;
                                                        }
                                                        phi_11353_ = _e5784_;
                                                    } else {
                                                        phi_11353_ = _e5317_;
                                                    }
                                                    let _e5793_ = phi_11353_;
                                                    phi_11352_ = _e5793_;
                                                } else {
                                                    phi_11352_ = _e5317_;
                                                }
                                                let _e5795_ = phi_11352_;
                                                workgroupBarrier();
                                                if _e4859_ {
                                                    if (_e142_ < 128u) {
                                                        let _e5799_ = ((_e4862_ >> bitcast<u32>(1i)) + _e142_);
                                                        if (_e5799_ < _e148_) {
                                                            let _e5802_ = (_e142_ << bitcast<u32>(1i));
                                                            let _e5803_ = (64u + _e5802_);
                                                            let _e5804_ = (_e4856_ == 1u);
                                                            if _e5804_ {
                                                                local_3_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                let _e5805_ = (_e5802_ + 49u);
                                                                if (_e5805_ < 320u) {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e5808_ = buf_l[_e5805_];
                                                                let _e5811_ = local_3_[0];
                                                                if (_e5803_ < 320u) {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e5814_ = buf_l[_e5803_];
                                                                let _e5815_ = (_e5802_ + 34u);
                                                                if (_e5815_ < 320u) {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e5818_ = buf_l[_e5815_];
                                                                phi_10469_ = 1u;
                                                                phi_10472_ = ((0.5f * _e5808_) + (_e5811_ * (_e5814_ + _e5818_)));
                                                                loop {
                                                                    let _e5823_ = phi_10469_;
                                                                    let _e5825_ = phi_10472_;
                                                                    local_60_ = _e5825_;
                                                                    let _e5826_ = (_e5823_ < 8u);
                                                                    if _e5826_ {
                                                                        if _e5826_ {
                                                                        } else {
                                                                            phi_11364_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5828_ = local_3_[_e5823_];
                                                                        let _e5829_ = (2u * _e5823_);
                                                                        let _e5830_ = (_e5803_ - _e5829_);
                                                                        if (_e5830_ < 320u) {
                                                                        } else {
                                                                            phi_11364_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5833_ = buf_l[_e5830_];
                                                                        let _e5835_ = (_e5803_ - (30u - _e5829_));
                                                                        if (_e5835_ < 320u) {
                                                                        } else {
                                                                            phi_11364_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5838_ = buf_l[_e5835_];
                                                                        phi_10470_ = (_e5823_ + 1u);
                                                                        phi_10473_ = (_e5825_ + (_e5828_ * (_e5833_ + _e5838_)));
                                                                    } else {
                                                                        phi_10470_ = u32();
                                                                        phi_10473_ = f32();
                                                                    }
                                                                    let _e5844_ = phi_10470_;
                                                                    let _e5846_ = phi_10473_;
                                                                    phi_10469_ = _e5844_;
                                                                    phi_10472_ = _e5846_;
                                                                    phi_11364_ = _e5795_;
                                                                    if !(_e5826_) {
                                                                        break;
                                                                    }
                                                                }
                                                                let _e5849_ = phi_11364_;
                                                                if _e5849_ {
                                                                    break;
                                                                }
                                                                let _e5851_ = local_60_;
                                                                let _e5852_ = bitcast<u32>(_e5851_);
                                                                let _e5853_ = (_e5852_ & 2139095040u);
                                                                if (_e5853_ == 2139095040u) {
                                                                    phi_10520_ = true;
                                                                } else {
                                                                    phi_10520_ = (_e5853_ == 0u);
                                                                }
                                                                let _e5857_ = phi_10520_;
                                                                phi_11370_ = _e5849_;
                                                                phi_10733_ = bitcast<f32>(select(_e5852_, 0u, _e5857_));
                                                            } else {
                                                                if (_e4856_ == 2u) {
                                                                    local_4_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                    let _e5861_ = (_e5802_ + 33u);
                                                                    if (_e5861_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e5864_ = buf_l[_e5861_];
                                                                    let _e5867_ = local_4_[0];
                                                                    if (_e5803_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e5870_ = buf_l[_e5803_];
                                                                    let _e5871_ = (_e5802_ + 2u);
                                                                    if (_e5871_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e5874_ = buf_l[_e5871_];
                                                                    phi_10560_ = 1u;
                                                                    phi_10563_ = ((0.5f * _e5864_) + (_e5867_ * (_e5870_ + _e5874_)));
                                                                    loop {
                                                                        let _e5879_ = phi_10560_;
                                                                        let _e5881_ = phi_10563_;
                                                                        local_61_ = _e5881_;
                                                                        let _e5882_ = (_e5879_ < 16u);
                                                                        if _e5882_ {
                                                                            if _e5882_ {
                                                                            } else {
                                                                                phi_11361_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5884_ = local_4_[_e5879_];
                                                                            let _e5885_ = (2u * _e5879_);
                                                                            let _e5886_ = (_e5803_ - _e5885_);
                                                                            if (_e5886_ < 320u) {
                                                                            } else {
                                                                                phi_11361_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5889_ = buf_l[_e5886_];
                                                                            let _e5891_ = (_e5803_ - (62u - _e5885_));
                                                                            if (_e5891_ < 320u) {
                                                                            } else {
                                                                                phi_11361_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5894_ = buf_l[_e5891_];
                                                                            phi_10561_ = (_e5879_ + 1u);
                                                                            phi_10564_ = (_e5881_ + (_e5884_ * (_e5889_ + _e5894_)));
                                                                        } else {
                                                                            phi_10561_ = u32();
                                                                            phi_10564_ = f32();
                                                                        }
                                                                        let _e5900_ = phi_10561_;
                                                                        let _e5902_ = phi_10564_;
                                                                        phi_10560_ = _e5900_;
                                                                        phi_10563_ = _e5902_;
                                                                        phi_11361_ = _e5795_;
                                                                        if !(_e5882_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e5905_ = phi_11361_;
                                                                    if _e5905_ {
                                                                        break;
                                                                    }
                                                                    let _e5907_ = local_61_;
                                                                    let _e5908_ = bitcast<u32>(_e5907_);
                                                                    let _e5909_ = (_e5908_ & 2139095040u);
                                                                    if (_e5909_ == 2139095040u) {
                                                                        phi_10611_ = true;
                                                                    } else {
                                                                        phi_10611_ = (_e5909_ == 0u);
                                                                    }
                                                                    let _e5913_ = phi_10611_;
                                                                    phi_11373_ = _e5905_;
                                                                    phi_10732_ = bitcast<f32>(select(_e5908_, 0u, _e5913_));
                                                                } else {
                                                                    if _e4857_ {
                                                                        local_5_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                        let _e5916_ = (_e5802_ + 53u);
                                                                        if (_e5916_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e5919_ = buf_l[_e5916_];
                                                                        let _e5922_ = local_5_[0];
                                                                        if (_e5803_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e5925_ = buf_l[_e5803_];
                                                                        let _e5926_ = (_e5802_ + 42u);
                                                                        if (_e5926_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e5929_ = buf_l[_e5926_];
                                                                        phi_10651_ = 1u;
                                                                        phi_10654_ = ((0.5f * _e5919_) + (_e5922_ * (_e5925_ + _e5929_)));
                                                                        loop {
                                                                            let _e5934_ = phi_10651_;
                                                                            let _e5936_ = phi_10654_;
                                                                            local_62_ = _e5936_;
                                                                            let _e5937_ = (_e5934_ < 6u);
                                                                            if _e5937_ {
                                                                                if _e5937_ {
                                                                                } else {
                                                                                    phi_11349_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5939_ = local_5_[_e5934_];
                                                                                let _e5940_ = (2u * _e5934_);
                                                                                let _e5941_ = (_e5803_ - _e5940_);
                                                                                if (_e5941_ < 320u) {
                                                                                } else {
                                                                                    phi_11349_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5944_ = buf_l[_e5941_];
                                                                                let _e5946_ = (_e5803_ - (22u - _e5940_));
                                                                                if (_e5946_ < 320u) {
                                                                                } else {
                                                                                    phi_11349_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5949_ = buf_l[_e5946_];
                                                                                phi_10652_ = (_e5934_ + 1u);
                                                                                phi_10655_ = (_e5936_ + (_e5939_ * (_e5944_ + _e5949_)));
                                                                            } else {
                                                                                phi_10652_ = u32();
                                                                                phi_10655_ = f32();
                                                                            }
                                                                            let _e5955_ = phi_10652_;
                                                                            let _e5957_ = phi_10655_;
                                                                            phi_10651_ = _e5955_;
                                                                            phi_10654_ = _e5957_;
                                                                            phi_11349_ = _e5795_;
                                                                            if !(_e5937_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e5960_ = phi_11349_;
                                                                        if _e5960_ {
                                                                            break;
                                                                        }
                                                                        let _e5962_ = local_62_;
                                                                        let _e5963_ = bitcast<u32>(_e5962_);
                                                                        let _e5964_ = (_e5963_ & 2139095040u);
                                                                        if (_e5964_ == 2139095040u) {
                                                                            phi_10702_ = true;
                                                                        } else {
                                                                            phi_10702_ = (_e5964_ == 0u);
                                                                        }
                                                                        let _e5968_ = phi_10702_;
                                                                        phi_11376_ = _e5960_;
                                                                        phi_10731_ = bitcast<f32>(select(_e5963_, 0u, _e5968_));
                                                                    } else {
                                                                        if (_e5803_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e5973_ = buf_l[_e5803_];
                                                                        let _e5974_ = bitcast<u32>(_e5973_);
                                                                        let _e5975_ = (_e5974_ & 2139095040u);
                                                                        if (_e5975_ == 2139095040u) {
                                                                            phi_10725_ = true;
                                                                        } else {
                                                                            phi_10725_ = (_e5975_ == 0u);
                                                                        }
                                                                        let _e5979_ = phi_10725_;
                                                                        phi_11376_ = _e5795_;
                                                                        phi_10731_ = bitcast<f32>(select(_e5974_, 0u, _e5979_));
                                                                    }
                                                                    let _e5983_ = phi_11376_;
                                                                    let _e5985_ = phi_10731_;
                                                                    phi_11373_ = _e5983_;
                                                                    phi_10732_ = _e5985_;
                                                                }
                                                                let _e5987_ = phi_11373_;
                                                                let _e5989_ = phi_10732_;
                                                                phi_11370_ = _e5987_;
                                                                phi_10733_ = _e5989_;
                                                            }
                                                            let _e5991_ = phi_11370_;
                                                            let _e5993_ = phi_10733_;
                                                            if _e4853_ {
                                                                let _e5995_ = ((_e124_.z * _e148_) + _e5799_);
                                                                let _e5996_ = (_e5995_ < _e136_);
                                                                if _e5996_ {
                                                                    if _e5996_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e5995_] = _e5993_;
                                                                }
                                                            } else {
                                                                if _e5804_ {
                                                                    local = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                    let _e5999_ = (_e5802_ + 49u);
                                                                    if (_e5999_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e6002_ = buf_r[_e5999_];
                                                                    let _e6005_ = local[0];
                                                                    if (_e5803_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e6008_ = buf_r[_e5803_];
                                                                    let _e6009_ = (_e5802_ + 34u);
                                                                    if (_e6009_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e6012_ = buf_r[_e6009_];
                                                                    phi_10783_ = 1u;
                                                                    phi_10786_ = ((0.5f * _e6002_) + (_e6005_ * (_e6008_ + _e6012_)));
                                                                    loop {
                                                                        let _e6017_ = phi_10783_;
                                                                        let _e6019_ = phi_10786_;
                                                                        local_63_ = _e6019_;
                                                                        let _e6020_ = (_e6017_ < 8u);
                                                                        if _e6020_ {
                                                                            if _e6020_ {
                                                                            } else {
                                                                                phi_11384_ = true;
                                                                                break;
                                                                            }
                                                                            let _e6022_ = local[_e6017_];
                                                                            let _e6023_ = (2u * _e6017_);
                                                                            let _e6024_ = (_e5803_ - _e6023_);
                                                                            if (_e6024_ < 320u) {
                                                                            } else {
                                                                                phi_11384_ = true;
                                                                                break;
                                                                            }
                                                                            let _e6027_ = buf_r[_e6024_];
                                                                            let _e6029_ = (_e5803_ - (30u - _e6023_));
                                                                            if (_e6029_ < 320u) {
                                                                            } else {
                                                                                phi_11384_ = true;
                                                                                break;
                                                                            }
                                                                            let _e6032_ = buf_r[_e6029_];
                                                                            phi_10784_ = (_e6017_ + 1u);
                                                                            phi_10787_ = (_e6019_ + (_e6022_ * (_e6027_ + _e6032_)));
                                                                        } else {
                                                                            phi_10784_ = u32();
                                                                            phi_10787_ = f32();
                                                                        }
                                                                        let _e6038_ = phi_10784_;
                                                                        let _e6040_ = phi_10787_;
                                                                        phi_10783_ = _e6038_;
                                                                        phi_10786_ = _e6040_;
                                                                        phi_11384_ = _e5991_;
                                                                        if !(_e6020_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e6043_ = phi_11384_;
                                                                    if _e6043_ {
                                                                        break;
                                                                    }
                                                                    let _e6045_ = local_63_;
                                                                    let _e6046_ = bitcast<u32>(_e6045_);
                                                                    let _e6047_ = (_e6046_ & 2139095040u);
                                                                    if (_e6047_ == 2139095040u) {
                                                                        phi_10834_ = true;
                                                                    } else {
                                                                        phi_10834_ = (_e6047_ == 0u);
                                                                    }
                                                                    let _e6051_ = phi_10834_;
                                                                    phi_11047_ = bitcast<f32>(select(_e6046_, 0u, _e6051_));
                                                                } else {
                                                                    if (_e4856_ == 2u) {
                                                                        local_1_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                        let _e6055_ = (_e5802_ + 33u);
                                                                        if (_e6055_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e6058_ = buf_r[_e6055_];
                                                                        let _e6061_ = local_1_[0];
                                                                        if (_e5803_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e6064_ = buf_r[_e5803_];
                                                                        let _e6065_ = (_e5802_ + 2u);
                                                                        if (_e6065_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e6068_ = buf_r[_e6065_];
                                                                        phi_10874_ = 1u;
                                                                        phi_10877_ = ((0.5f * _e6058_) + (_e6061_ * (_e6064_ + _e6068_)));
                                                                        loop {
                                                                            let _e6073_ = phi_10874_;
                                                                            let _e6075_ = phi_10877_;
                                                                            local_64_ = _e6075_;
                                                                            let _e6076_ = (_e6073_ < 16u);
                                                                            if _e6076_ {
                                                                                if _e6076_ {
                                                                                } else {
                                                                                    phi_11381_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e6078_ = local_1_[_e6073_];
                                                                                let _e6079_ = (2u * _e6073_);
                                                                                let _e6080_ = (_e5803_ - _e6079_);
                                                                                if (_e6080_ < 320u) {
                                                                                } else {
                                                                                    phi_11381_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e6083_ = buf_r[_e6080_];
                                                                                let _e6085_ = (_e5803_ - (62u - _e6079_));
                                                                                if (_e6085_ < 320u) {
                                                                                } else {
                                                                                    phi_11381_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e6088_ = buf_r[_e6085_];
                                                                                phi_10875_ = (_e6073_ + 1u);
                                                                                phi_10878_ = (_e6075_ + (_e6078_ * (_e6083_ + _e6088_)));
                                                                            } else {
                                                                                phi_10875_ = u32();
                                                                                phi_10878_ = f32();
                                                                            }
                                                                            let _e6094_ = phi_10875_;
                                                                            let _e6096_ = phi_10878_;
                                                                            phi_10874_ = _e6094_;
                                                                            phi_10877_ = _e6096_;
                                                                            phi_11381_ = _e5991_;
                                                                            if !(_e6076_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e6099_ = phi_11381_;
                                                                        if _e6099_ {
                                                                            break;
                                                                        }
                                                                        let _e6101_ = local_64_;
                                                                        let _e6102_ = bitcast<u32>(_e6101_);
                                                                        let _e6103_ = (_e6102_ & 2139095040u);
                                                                        if (_e6103_ == 2139095040u) {
                                                                            phi_10925_ = true;
                                                                        } else {
                                                                            phi_10925_ = (_e6103_ == 0u);
                                                                        }
                                                                        let _e6107_ = phi_10925_;
                                                                        phi_11046_ = bitcast<f32>(select(_e6102_, 0u, _e6107_));
                                                                    } else {
                                                                        if _e4857_ {
                                                                            local_2_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                            let _e6110_ = (_e5802_ + 53u);
                                                                            if (_e6110_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e6113_ = buf_r[_e6110_];
                                                                            let _e6116_ = local_2_[0];
                                                                            if (_e5803_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e6119_ = buf_r[_e5803_];
                                                                            let _e6120_ = (_e5802_ + 42u);
                                                                            if (_e6120_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e6123_ = buf_r[_e6120_];
                                                                            phi_10965_ = 1u;
                                                                            phi_10968_ = ((0.5f * _e6113_) + (_e6116_ * (_e6119_ + _e6123_)));
                                                                            loop {
                                                                                let _e6128_ = phi_10965_;
                                                                                let _e6130_ = phi_10968_;
                                                                                local_65_ = _e6130_;
                                                                                let _e6131_ = (_e6128_ < 6u);
                                                                                if _e6131_ {
                                                                                    if _e6131_ {
                                                                                    } else {
                                                                                        phi_11367_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e6133_ = local_2_[_e6128_];
                                                                                    let _e6134_ = (2u * _e6128_);
                                                                                    let _e6135_ = (_e5803_ - _e6134_);
                                                                                    if (_e6135_ < 320u) {
                                                                                    } else {
                                                                                        phi_11367_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e6138_ = buf_r[_e6135_];
                                                                                    let _e6140_ = (_e5803_ - (22u - _e6134_));
                                                                                    if (_e6140_ < 320u) {
                                                                                    } else {
                                                                                        phi_11367_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e6143_ = buf_r[_e6140_];
                                                                                    phi_10966_ = (_e6128_ + 1u);
                                                                                    phi_10969_ = (_e6130_ + (_e6133_ * (_e6138_ + _e6143_)));
                                                                                } else {
                                                                                    phi_10966_ = u32();
                                                                                    phi_10969_ = f32();
                                                                                }
                                                                                let _e6149_ = phi_10966_;
                                                                                let _e6151_ = phi_10969_;
                                                                                phi_10965_ = _e6149_;
                                                                                phi_10968_ = _e6151_;
                                                                                phi_11367_ = _e5991_;
                                                                                if !(_e6131_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e6154_ = phi_11367_;
                                                                            if _e6154_ {
                                                                                break;
                                                                            }
                                                                            let _e6156_ = local_65_;
                                                                            let _e6157_ = bitcast<u32>(_e6156_);
                                                                            let _e6158_ = (_e6157_ & 2139095040u);
                                                                            if (_e6158_ == 2139095040u) {
                                                                                phi_11016_ = true;
                                                                            } else {
                                                                                phi_11016_ = (_e6158_ == 0u);
                                                                            }
                                                                            let _e6162_ = phi_11016_;
                                                                            phi_11045_ = bitcast<f32>(select(_e6157_, 0u, _e6162_));
                                                                        } else {
                                                                            if (_e5803_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e6167_ = buf_r[_e5803_];
                                                                            let _e6168_ = bitcast<u32>(_e6167_);
                                                                            let _e6169_ = (_e6168_ & 2139095040u);
                                                                            if (_e6169_ == 2139095040u) {
                                                                                phi_11039_ = true;
                                                                            } else {
                                                                                phi_11039_ = (_e6169_ == 0u);
                                                                            }
                                                                            let _e6173_ = phi_11039_;
                                                                            phi_11045_ = bitcast<f32>(select(_e6168_, 0u, _e6173_));
                                                                        }
                                                                        let _e6177_ = phi_11045_;
                                                                        phi_11046_ = _e6177_;
                                                                    }
                                                                    let _e6179_ = phi_11046_;
                                                                    phi_11047_ = _e6179_;
                                                                }
                                                                let _e6181_ = phi_11047_;
                                                                let _e6184_ = (((_e124_.z * _e148_) + _e5799_) * 2u);
                                                                let _e6185_ = (_e6184_ < _e136_);
                                                                if _e6185_ {
                                                                    if _e6185_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e6184_] = _e5993_;
                                                                }
                                                                let _e6188_ = (_e6184_ + 1u);
                                                                let _e6189_ = (_e6188_ < _e136_);
                                                                if _e6189_ {
                                                                    if _e6189_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e6188_] = _e6181_;
                                                                }
                                                            }
                                                        }
                                                    }
                                                } else {
                                                    if (_e4865_ < _e148_) {
                                                        if _e5323_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e6193_ = buf_l[_e5322_];
                                                        if _e4853_ {
                                                            let _e6195_ = ((_e124_.z * _e148_) + _e4865_);
                                                            let _e6196_ = (_e6195_ < _e136_);
                                                            if _e6196_ {
                                                                if _e6196_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                primary_out.member[_e6195_] = _e6193_;
                                                            }
                                                        } else {
                                                            if _e5323_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e6200_ = buf_r[_e5322_];
                                                            let _e6203_ = (((_e124_.z * _e148_) + _e4865_) * 2u);
                                                            let _e6204_ = (_e6203_ < _e136_);
                                                            if _e6204_ {
                                                                if _e6204_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                primary_out.member[_e6203_] = _e6193_;
                                                            }
                                                            let _e6207_ = (_e6203_ + 1u);
                                                            let _e6208_ = (_e6207_ < _e136_);
                                                            if _e6208_ {
                                                                if _e6208_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                primary_out.member[_e6207_] = _e6200_;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            break;
        }
    }
    return;
}

@compute @workgroup_size(256, 1, 1) 
fn readout_downsample_256(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>, @builtin(subgroup_invocation_id) sg_lid: u32) {
    wg_id_1_ = wg_id;
    local_id_1_ = local_id;
    sg_lid_1_ = sg_lid;
    function_();
    return;
}
