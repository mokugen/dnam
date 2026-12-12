struct type_5_ {
    member: array<f32>,
}

struct type_9_ {
    member: array<vec4<f32>>,
}

struct type_17_ {
    member: u32,
    member_1_: u32,
    member_2_: u32,
    member_3_: u32,
    member_4_: u32,
    member_5_: u32,
    member_6_: u32,
    member_7_: u32,
}

struct type_18_ {
    member: type_17_,
}

struct type_20_ {
    member: f32,
    member_1_: f32,
}

var<private> wg_id_1_: vec3<u32>;
var<private> local_id_1_: vec3<u32>;
@group(0) @binding(0) 
var<uniform> uniforms: type_18_;
@group(0) @binding(1) 
var<storage> l2_taps: type_9_;
@group(0) @binding(2) 
var<storage> l4_taps: type_9_;
@group(0) @binding(3) 
var<storage> readout_params: type_9_;
@group(0) @binding(4) 
var<storage> dry_or_upstream_adj: type_9_;
@group(0) @binding(5) 
var<storage, read_write> primary_out: type_5_;
@group(0) @binding(6) 
var<storage, read_write> l4_adj_out: type_9_;
@group(0) @binding(7) 
var<storage, read_write> weight_grads: type_9_;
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
    var phi_11829_: bool;
    var phi_258_: u32;
    var phi_282_: u32;
    var phi_309_: vec4<f32>;
    var phi_320_: f32;
    var phi_337_: vec4<f32>;
    var phi_348_: f32;
    var phi_349_: f32;
    var phi_360_: bool;
    var phi_376_: bool;
    var phi_383_: type_20_;
    var phi_384_: type_20_;
    var phi_401_: vec4<f32>;
    var phi_412_: f32;
    var phi_429_: vec4<f32>;
    var phi_440_: f32;
    var phi_441_: f32;
    var phi_452_: bool;
    var phi_468_: bool;
    var phi_475_: type_20_;
    var phi_476_: type_20_;
    var phi_477_: bool;
    var phi_481_: type_20_;
    var phi_482_: type_20_;
    var phi_530_: u32;
    var phi_557_: vec4<f32>;
    var phi_568_: f32;
    var phi_585_: vec4<f32>;
    var phi_596_: f32;
    var phi_597_: f32;
    var phi_608_: bool;
    var phi_624_: bool;
    var phi_631_: type_20_;
    var phi_632_: type_20_;
    var phi_649_: vec4<f32>;
    var phi_660_: f32;
    var phi_677_: vec4<f32>;
    var phi_688_: f32;
    var phi_689_: f32;
    var phi_700_: bool;
    var phi_716_: bool;
    var phi_723_: type_20_;
    var phi_724_: type_20_;
    var phi_725_: bool;
    var phi_729_: type_20_;
    var phi_730_: type_20_;
    var phi_735_: type_20_;
    var phi_804_: u32;
    var phi_807_: f32;
    var phi_805_: u32;
    var phi_808_: f32;
    var phi_11879_: bool;
    var local_32_: f32;
    var phi_855_: bool;
    var phi_895_: u32;
    var phi_898_: f32;
    var phi_896_: u32;
    var phi_899_: f32;
    var phi_11876_: bool;
    var local_33_: f32;
    var phi_946_: bool;
    var phi_986_: u32;
    var phi_989_: f32;
    var phi_987_: u32;
    var phi_990_: f32;
    var phi_11819_: bool;
    var local_34_: f32;
    var phi_1037_: bool;
    var phi_1060_: bool;
    var phi_11892_: bool;
    var phi_1066_: f32;
    var phi_11889_: bool;
    var phi_1067_: f32;
    var phi_11886_: bool;
    var phi_1068_: f32;
    var phi_1119_: u32;
    var phi_1122_: f32;
    var phi_1120_: u32;
    var phi_1123_: f32;
    var phi_11900_: bool;
    var local_35_: f32;
    var phi_1170_: bool;
    var phi_1210_: u32;
    var phi_1213_: f32;
    var phi_1211_: u32;
    var phi_1214_: f32;
    var phi_11897_: bool;
    var local_36_: f32;
    var phi_1261_: bool;
    var phi_1301_: u32;
    var phi_1304_: f32;
    var phi_1302_: u32;
    var phi_1305_: f32;
    var phi_11882_: bool;
    var local_37_: f32;
    var phi_1352_: bool;
    var phi_1375_: bool;
    var phi_11916_: bool;
    var phi_1381_: f32;
    var phi_11913_: bool;
    var phi_1382_: f32;
    var phi_11910_: bool;
    var phi_1383_: f32;
    var phi_11908_: bool;
    var phi_11907_: bool;
    var phi_11906_: bool;
    var phi_11905_: bool;
    var phi_11904_: bool;
    var phi_259_: u32;
    var phi_11903_: bool;
    var phi_1476_: vec4<f32>;
    var phi_1477_: vec4<f32>;
    var phi_1489_: bool;
    var phi_1516_: bool;
    var phi_1522_: f32;
    var phi_1561_: vec4<f32>;
    var phi_1562_: vec4<f32>;
    var phi_1563_: vec4<f32>;
    var phi_1575_: bool;
    var phi_1601_: bool;
    var phi_1607_: f32;
    var phi_1663_: u32;
    var phi_1666_: f32;
    var phi_1664_: u32;
    var phi_1667_: f32;
    var phi_11796_: bool;
    var local_38_: f32;
    var phi_1714_: bool;
    var phi_1754_: u32;
    var phi_1757_: f32;
    var phi_1755_: u32;
    var phi_1758_: f32;
    var phi_11793_: bool;
    var local_39_: f32;
    var phi_1805_: bool;
    var phi_1845_: u32;
    var phi_1848_: f32;
    var phi_1846_: u32;
    var phi_1849_: f32;
    var phi_11771_: bool;
    var local_40_: f32;
    var phi_1896_: bool;
    var phi_1919_: bool;
    var phi_11808_: bool;
    var phi_1925_: f32;
    var phi_11805_: bool;
    var phi_1926_: f32;
    var phi_11802_: bool;
    var phi_1927_: f32;
    var phi_1965_: u32;
    var phi_1968_: f32;
    var phi_1966_: u32;
    var phi_1969_: f32;
    var phi_11816_: bool;
    var local_41_: f32;
    var phi_2016_: bool;
    var phi_2056_: u32;
    var phi_2059_: f32;
    var phi_2057_: u32;
    var phi_2060_: f32;
    var phi_11813_: bool;
    var local_42_: f32;
    var phi_2107_: bool;
    var phi_2147_: u32;
    var phi_2150_: f32;
    var phi_2148_: u32;
    var phi_2151_: f32;
    var phi_11799_: bool;
    var local_43_: f32;
    var phi_2198_: bool;
    var phi_2221_: bool;
    var phi_2227_: f32;
    var phi_2228_: f32;
    var phi_2229_: f32;
    var phi_2230_: f32;
    var phi_2422_: u32;
    var phi_2441_: vec4<f32>;
    var phi_2442_: vec4<f32>;
    var phi_2454_: bool;
    var phi_2480_: bool;
    var phi_2486_: f32;
    var phi_2524_: bool;
    var phi_2530_: f32;
    var phi_2561_: bool;
    var phi_2570_: u32;
    var phi_2573_: f32;
    var phi_2571_: u32;
    var phi_2574_: f32;
    var phi_11200_: bool;
    var local_44_: f32;
    var phi_2619_: bool;
    var phi_11212_: bool;
    var phi_2625_: f32;
    var phi_2654_: bool;
    var phi_2663_: u32;
    var phi_2666_: f32;
    var phi_2664_: u32;
    var phi_2667_: f32;
    var phi_11197_: bool;
    var local_45_: f32;
    var phi_2712_: bool;
    var phi_11218_: bool;
    var phi_2718_: f32;
    var phi_2747_: bool;
    var phi_2756_: u32;
    var phi_2759_: f32;
    var phi_2757_: u32;
    var phi_2760_: f32;
    var phi_11184_: bool;
    var local_46_: f32;
    var phi_2805_: bool;
    var phi_11224_: bool;
    var phi_2811_: f32;
    var phi_11223_: bool;
    var phi_2812_: f32;
    var phi_11217_: bool;
    var phi_2813_: f32;
    var phi_11211_: bool;
    var phi_2814_: f32;
    var phi_11207_: bool;
    var phi_2815_: f32;
    var phi_11206_: bool;
    var phi_2816_: f32;
    var phi_2849_: bool;
    var phi_2855_: f32;
    var phi_2886_: bool;
    var phi_2895_: u32;
    var phi_2898_: f32;
    var phi_2896_: u32;
    var phi_2899_: f32;
    var phi_11232_: bool;
    var local_47_: f32;
    var phi_2944_: bool;
    var phi_11246_: bool;
    var phi_2950_: f32;
    var phi_2979_: bool;
    var phi_2988_: u32;
    var phi_2991_: f32;
    var phi_2989_: u32;
    var phi_2992_: f32;
    var phi_11229_: bool;
    var local_48_: f32;
    var phi_3037_: bool;
    var phi_11252_: bool;
    var phi_3043_: f32;
    var phi_3072_: bool;
    var phi_3081_: u32;
    var phi_3084_: f32;
    var phi_3082_: u32;
    var phi_3085_: f32;
    var phi_11203_: bool;
    var local_49_: f32;
    var phi_3130_: bool;
    var phi_11258_: bool;
    var phi_3136_: f32;
    var phi_11257_: bool;
    var phi_3137_: f32;
    var phi_11251_: bool;
    var phi_3138_: f32;
    var phi_11245_: bool;
    var phi_3139_: f32;
    var phi_11241_: bool;
    var phi_3140_: f32;
    var phi_11240_: bool;
    var phi_3141_: f32;
    var phi_11239_: bool;
    var phi_3142_: f32;
    var phi_3183_: bool;
    var phi_3189_: f32;
    var phi_3220_: bool;
    var phi_3229_: u32;
    var phi_3232_: f32;
    var phi_3230_: u32;
    var phi_3233_: f32;
    var phi_11266_: bool;
    var local_50_: f32;
    var phi_3278_: bool;
    var phi_11280_: bool;
    var phi_3284_: f32;
    var phi_3313_: bool;
    var phi_3322_: u32;
    var phi_3325_: f32;
    var phi_3323_: u32;
    var phi_3326_: f32;
    var phi_11263_: bool;
    var local_51_: f32;
    var phi_3371_: bool;
    var phi_11286_: bool;
    var phi_3377_: f32;
    var phi_3406_: bool;
    var phi_3415_: u32;
    var phi_3418_: f32;
    var phi_3416_: u32;
    var phi_3419_: f32;
    var phi_11235_: bool;
    var local_52_: f32;
    var phi_3464_: bool;
    var phi_11292_: bool;
    var phi_3470_: f32;
    var phi_11291_: bool;
    var phi_3471_: f32;
    var phi_11285_: bool;
    var phi_3472_: f32;
    var phi_11279_: bool;
    var phi_3473_: f32;
    var phi_11275_: bool;
    var phi_3474_: f32;
    var phi_11274_: bool;
    var phi_3475_: f32;
    var phi_11273_: bool;
    var phi_3477_: f32;
    var phi_3478_: bool;
    var phi_3521_: bool;
    var phi_3527_: f32;
    var phi_3558_: bool;
    var phi_3567_: u32;
    var phi_3570_: f32;
    var phi_3568_: u32;
    var phi_3571_: f32;
    var phi_11300_: bool;
    var local_53_: f32;
    var phi_3616_: bool;
    var phi_11379_: bool;
    var phi_3622_: f32;
    var phi_3651_: bool;
    var phi_3660_: u32;
    var phi_3663_: f32;
    var phi_3661_: u32;
    var phi_3664_: f32;
    var phi_11297_: bool;
    var local_54_: f32;
    var phi_3709_: bool;
    var phi_11385_: bool;
    var phi_3715_: f32;
    var phi_3744_: bool;
    var phi_3753_: u32;
    var phi_3756_: f32;
    var phi_3754_: u32;
    var phi_3757_: f32;
    var phi_11269_: bool;
    var local_55_: f32;
    var phi_3802_: bool;
    var phi_11391_: bool;
    var phi_3808_: f32;
    var phi_11390_: bool;
    var phi_3809_: f32;
    var phi_11384_: bool;
    var phi_3810_: f32;
    var phi_11378_: bool;
    var phi_3811_: f32;
    var phi_11374_: bool;
    var phi_3812_: f32;
    var phi_11373_: bool;
    var phi_3813_: f32;
    var phi_11372_: bool;
    var phi_3815_: f32;
    var phi_3816_: bool;
    var phi_11371_: bool;
    var phi_3817_: f32;
    var phi_3818_: bool;
    var phi_3835_: vec4<f32>;
    var phi_3848_: vec4<f32>;
    var phi_3861_: vec4<f32>;
    var phi_3877_: vec4<f32>;
    var phi_3890_: vec4<f32>;
    var phi_3903_: vec4<f32>;
    var phi_3916_: vec4<f32>;
    var phi_3929_: vec4<f32>;
    var phi_3942_: vec4<f32>;
    var phi_3958_: vec4<f32>;
    var phi_3971_: vec4<f32>;
    var phi_3984_: vec4<f32>;
    var phi_3997_: vec4<f32>;
    var phi_4009_: bool;
    var phi_4036_: vec4<f32>;
    var phi_4049_: vec4<f32>;
    var phi_4062_: vec4<f32>;
    var phi_4074_: vec4<f32>;
    var phi_4087_: vec4<f32>;
    var phi_4100_: vec4<f32>;
    var phi_4177_: vec4<f32>;
    var phi_4190_: vec4<f32>;
    var phi_4203_: vec4<f32>;
    var phi_4257_: f32;
    var phi_4279_: bool;
    var phi_4295_: bool;
    var phi_4311_: bool;
    var phi_4327_: bool;
    var phi_4363_: bool;
    var phi_4379_: bool;
    var phi_4395_: bool;
    var phi_4411_: bool;
    var phi_4447_: bool;
    var phi_4463_: bool;
    var phi_4479_: bool;
    var phi_4495_: bool;
    var phi_4513_: u32;
    var phi_4547_: bool;
    var phi_4563_: bool;
    var phi_4579_: bool;
    var phi_4595_: bool;
    var phi_4514_: u32;
    var phi_11303_: bool;
    var phi_4662_: vec4<f32>;
    var phi_4675_: vec4<f32>;
    var phi_4688_: vec4<f32>;
    var phi_4701_: vec4<f32>;
    var phi_4714_: vec4<f32>;
    var phi_4727_: vec4<f32>;
    var phi_4805_: vec4<f32>;
    var phi_4818_: vec4<f32>;
    var phi_4831_: vec4<f32>;
    var phi_4885_: f32;
    var phi_4908_: bool;
    var phi_4924_: bool;
    var phi_4940_: bool;
    var phi_4956_: bool;
    var phi_4992_: bool;
    var phi_5008_: bool;
    var phi_5024_: bool;
    var phi_5040_: bool;
    var phi_5076_: bool;
    var phi_5092_: bool;
    var phi_5108_: bool;
    var phi_5124_: bool;
    var phi_5142_: u32;
    var phi_5176_: bool;
    var phi_5192_: bool;
    var phi_5208_: bool;
    var phi_5224_: bool;
    var phi_5143_: u32;
    var phi_11396_: bool;
    var phi_11457_: bool;
    var phi_5277_: f32;
    var phi_5278_: array<vec4<f32>, 3>;
    var phi_5279_: array<vec4<f32>, 3>;
    var phi_11456_: bool;
    var phi_5280_: f32;
    var phi_5281_: array<vec4<f32>, 3>;
    var phi_5282_: array<vec4<f32>, 3>;
    var phi_5283_: array<vec4<f32>, 3>;
    var phi_5284_: array<vec4<f32>, 3>;
    var phi_5305_: bool;
    var phi_5321_: bool;
    var phi_5340_: u32;
    var phi_5341_: u32;
    var phi_11448_: bool;
    var phi_5401_: bool;
    var phi_5419_: bool;
    var phi_5438_: bool;
    var phi_5454_: bool;
    var phi_5473_: u32;
    var phi_5474_: u32;
    var phi_11458_: bool;
    var phi_5534_: bool;
    var phi_5552_: bool;
    var phi_5588_: bool;
    var phi_5604_: bool;
    var phi_5623_: u32;
    var phi_5624_: u32;
    var phi_11470_: bool;
    var phi_5684_: bool;
    var phi_5702_: bool;
    var phi_5721_: bool;
    var phi_5737_: bool;
    var phi_5756_: u32;
    var phi_5757_: u32;
    var phi_11484_: bool;
    var phi_5817_: bool;
    var phi_5835_: bool;
    var phi_5871_: bool;
    var phi_5887_: bool;
    var phi_5906_: u32;
    var phi_5907_: u32;
    var phi_11496_: bool;
    var phi_5967_: bool;
    var phi_5985_: bool;
    var phi_6004_: bool;
    var phi_6020_: bool;
    var phi_6039_: u32;
    var phi_6040_: u32;
    var phi_11510_: bool;
    var phi_6100_: bool;
    var phi_6118_: bool;
    var phi_6154_: bool;
    var phi_6170_: bool;
    var phi_6189_: u32;
    var phi_6190_: u32;
    var phi_11522_: bool;
    var phi_6250_: bool;
    var phi_6268_: bool;
    var phi_6287_: bool;
    var phi_6303_: bool;
    var phi_6322_: u32;
    var phi_6323_: u32;
    var phi_11536_: bool;
    var phi_6383_: bool;
    var phi_6401_: bool;
    var phi_6437_: bool;
    var phi_6453_: bool;
    var phi_6472_: u32;
    var phi_6473_: u32;
    var phi_11548_: bool;
    var phi_6533_: bool;
    var phi_6551_: bool;
    var phi_6570_: bool;
    var phi_6586_: bool;
    var phi_6605_: u32;
    var phi_6606_: u32;
    var phi_11562_: bool;
    var phi_6666_: bool;
    var phi_6684_: bool;
    var phi_6720_: bool;
    var phi_6736_: bool;
    var phi_6755_: u32;
    var phi_6756_: u32;
    var phi_11574_: bool;
    var phi_6816_: bool;
    var phi_6834_: bool;
    var phi_6853_: bool;
    var phi_6869_: bool;
    var phi_6888_: u32;
    var phi_6889_: u32;
    var phi_11588_: bool;
    var phi_6949_: bool;
    var phi_6967_: bool;
    var phi_7006_: bool;
    var phi_7022_: bool;
    var phi_7041_: u32;
    var phi_7042_: u32;
    var phi_11600_: bool;
    var phi_7102_: bool;
    var phi_7120_: bool;
    var phi_7139_: bool;
    var phi_7155_: bool;
    var phi_7174_: u32;
    var phi_7175_: u32;
    var phi_11614_: bool;
    var phi_7235_: bool;
    var phi_7253_: bool;
    var phi_7289_: bool;
    var phi_7305_: bool;
    var phi_7324_: u32;
    var phi_7325_: u32;
    var phi_11626_: bool;
    var phi_7385_: bool;
    var phi_7403_: bool;
    var phi_7422_: bool;
    var phi_7438_: bool;
    var phi_7457_: u32;
    var phi_7458_: u32;
    var phi_11640_: bool;
    var phi_7518_: bool;
    var phi_7536_: bool;
    var phi_7572_: bool;
    var phi_7588_: bool;
    var phi_7607_: u32;
    var phi_7608_: u32;
    var phi_11652_: bool;
    var phi_7668_: bool;
    var phi_7686_: bool;
    var phi_7705_: bool;
    var phi_7721_: bool;
    var phi_7740_: u32;
    var phi_7741_: u32;
    var phi_11666_: bool;
    var phi_7801_: bool;
    var phi_7819_: bool;
    var phi_7855_: bool;
    var phi_7871_: bool;
    var phi_7890_: u32;
    var phi_7891_: u32;
    var phi_11678_: bool;
    var phi_7951_: bool;
    var phi_7969_: bool;
    var phi_7988_: bool;
    var phi_8004_: bool;
    var phi_8023_: u32;
    var phi_8024_: u32;
    var phi_11692_: bool;
    var phi_8084_: bool;
    var phi_8102_: bool;
    var phi_8138_: bool;
    var phi_8154_: bool;
    var phi_8173_: u32;
    var phi_8174_: u32;
    var phi_11704_: bool;
    var phi_8234_: bool;
    var phi_8252_: bool;
    var phi_8271_: bool;
    var phi_8287_: bool;
    var phi_8306_: u32;
    var phi_8307_: u32;
    var phi_11718_: bool;
    var phi_8367_: bool;
    var phi_8385_: bool;
    var phi_8421_: bool;
    var phi_8437_: bool;
    var phi_8456_: u32;
    var phi_8457_: u32;
    var phi_11730_: bool;
    var phi_8517_: bool;
    var phi_8535_: bool;
    var phi_8554_: bool;
    var phi_8570_: bool;
    var phi_8589_: u32;
    var phi_8590_: u32;
    var phi_11744_: bool;
    var phi_8650_: bool;
    var phi_8668_: bool;
    var phi_11764_: bool;
    var phi_8700_: bool;
    var phi_8735_: u32;
    var phi_8736_: u32;
    var phi_11756_: bool;
    var phi_8796_: bool;
    var phi_8870_: u32;
    var phi_8873_: f32;
    var phi_8875_: f32;
    var phi_8898_: vec4<f32>;
    var phi_8910_: bool;
    var phi_8930_: vec4<f32>;
    var phi_8943_: vec4<f32>;
    var phi_8956_: vec4<f32>;
    var phi_8969_: vec4<f32>;
    var phi_8982_: vec4<f32>;
    var phi_8995_: vec4<f32>;
    var phi_9062_: vec4<f32>;
    var phi_9075_: vec4<f32>;
    var phi_9088_: vec4<f32>;
    var phi_9100_: vec4<f32>;
    var phi_9113_: vec4<f32>;
    var phi_9126_: vec4<f32>;
    var phi_9174_: f32;
    var phi_9187_: bool;
    var phi_9209_: vec4<f32>;
    var phi_9222_: vec4<f32>;
    var phi_9235_: vec4<f32>;
    var phi_9248_: vec4<f32>;
    var phi_9261_: vec4<f32>;
    var phi_9274_: vec4<f32>;
    var phi_9342_: vec4<f32>;
    var phi_9355_: vec4<f32>;
    var phi_9368_: vec4<f32>;
    var phi_9381_: vec4<f32>;
    var phi_9394_: vec4<f32>;
    var phi_9407_: vec4<f32>;
    var phi_9455_: f32;
    var phi_9468_: bool;
    var phi_9475_: f32;
    var phi_8871_: u32;
    var phi_8874_: f32;
    var phi_8876_: f32;
    var phi_11063_: bool;
    var local_56_: f32;
    var phi_9487_: bool;
    var local_57_: f32;
    var phi_9503_: bool;
    var phi_11126_: bool;
    var phi_9510_: type_20_;
    var phi_9554_: u32;
    var phi_9557_: f32;
    var phi_9559_: f32;
    var phi_9582_: vec4<f32>;
    var phi_9594_: bool;
    var phi_9614_: vec4<f32>;
    var phi_9627_: vec4<f32>;
    var phi_9640_: vec4<f32>;
    var phi_9653_: vec4<f32>;
    var phi_9666_: vec4<f32>;
    var phi_9679_: vec4<f32>;
    var phi_9746_: vec4<f32>;
    var phi_9759_: vec4<f32>;
    var phi_9772_: vec4<f32>;
    var phi_9784_: vec4<f32>;
    var phi_9797_: vec4<f32>;
    var phi_9810_: vec4<f32>;
    var phi_9858_: f32;
    var phi_9871_: bool;
    var phi_9893_: vec4<f32>;
    var phi_9906_: vec4<f32>;
    var phi_9919_: vec4<f32>;
    var phi_9932_: vec4<f32>;
    var phi_9945_: vec4<f32>;
    var phi_9958_: vec4<f32>;
    var phi_10026_: vec4<f32>;
    var phi_10039_: vec4<f32>;
    var phi_10052_: vec4<f32>;
    var phi_10065_: vec4<f32>;
    var phi_10078_: vec4<f32>;
    var phi_10091_: vec4<f32>;
    var phi_10139_: f32;
    var phi_10152_: bool;
    var phi_10159_: f32;
    var phi_9555_: u32;
    var phi_9558_: f32;
    var phi_9560_: f32;
    var phi_11102_: bool;
    var local_58_: f32;
    var phi_10171_: bool;
    var local_59_: f32;
    var phi_10187_: bool;
    var phi_11153_: bool;
    var phi_10194_: type_20_;
    var phi_11152_: bool;
    var phi_10199_: type_20_;
    var phi_11150_: bool;
    var phi_11149_: bool;
    var phi_10266_: u32;
    var phi_10269_: f32;
    var phi_10267_: u32;
    var phi_10270_: f32;
    var phi_11161_: bool;
    var local_60_: f32;
    var phi_10317_: bool;
    var phi_10357_: u32;
    var phi_10360_: f32;
    var phi_10358_: u32;
    var phi_10361_: f32;
    var phi_11158_: bool;
    var local_61_: f32;
    var phi_10408_: bool;
    var phi_10448_: u32;
    var phi_10451_: f32;
    var phi_10449_: u32;
    var phi_10452_: f32;
    var phi_11146_: bool;
    var local_62_: f32;
    var phi_10499_: bool;
    var phi_10522_: bool;
    var phi_11173_: bool;
    var phi_10528_: f32;
    var phi_11170_: bool;
    var phi_10529_: f32;
    var phi_11167_: bool;
    var phi_10530_: f32;
    var phi_10580_: u32;
    var phi_10583_: f32;
    var phi_10581_: u32;
    var phi_10584_: f32;
    var phi_11181_: bool;
    var local_63_: f32;
    var phi_10631_: bool;
    var phi_10671_: u32;
    var phi_10674_: f32;
    var phi_10672_: u32;
    var phi_10675_: f32;
    var phi_11178_: bool;
    var local_64_: f32;
    var phi_10722_: bool;
    var phi_10762_: u32;
    var phi_10765_: f32;
    var phi_10763_: u32;
    var phi_10766_: f32;
    var phi_11164_: bool;
    var local_65_: f32;
    var phi_10813_: bool;
    var phi_10836_: bool;
    var phi_10842_: f32;
    var phi_10843_: f32;
    var phi_10844_: f32;

    switch bitcast<i32>(0u) {
        default: {
            let _e123_ = wg_id_1_;
            let _e124_ = local_id_1_;
            let _e126_ = arrayLength((&l2_taps.member));
            let _e128_ = arrayLength((&l4_taps.member));
            let _e130_ = arrayLength((&readout_params.member));
            let _e132_ = arrayLength((&dry_or_upstream_adj.member));
            let _e134_ = arrayLength((&primary_out.member));
            let _e136_ = arrayLength((&l4_adj_out.member));
            let _e138_ = arrayLength((&weight_grads.member));
            let _e140_ = (_e124_.x & 255u);
            let _e143_ = uniforms.member.member;
            let _e146_ = uniforms.member.member_1_;
            let _e149_ = uniforms.member.member_2_;
            let _e152_ = uniforms.member.member_3_;
            if (_e143_ == 0u) {
            } else {
                if (_e146_ == 0u) {
                } else {
                    if (_e149_ == 0u) {
                    } else {
                        if (_e152_ == 0u) {
                        } else {
                            let _e159_ = uniforms.member.member_4_;
                            if (_e159_ == 0u) {
                                let _e163_ = uniforms.member.member_7_;
                                let _e166_ = uniforms.member.member_6_;
                                let _e168_ = ((_e166_ & 1u) != 0u);
                                let _e173_ = uniforms.member.member_5_;
                                let _e174_ = (_e173_ == 3u);
                                let _e175_ = select(1u, 2u, _e174_);
                                let _e176_ = (_e173_ != 0u);
                                if (_e123_.z >= _e152_) {
                                } else {
                                    let _e181_ = (_e123_.x * 256u);
                                    if (_e181_ >= _e143_) {
                                    } else {
                                        let _e186_ = (((_e123_.z * select(2u, 1u, _e168_)) * _e163_) * _e146_);
                                        if (_e123_.y < _e149_) {
                                            let _e189_ = ((_e123_.z * _e149_) + _e123_.y);
                                            phi_11829_ = false;
                                            phi_258_ = 0u;
                                            loop {
                                                let _e191_ = phi_11829_;
                                                let _e193_ = phi_258_;
                                                let _e194_ = (_e193_ < 24u);
                                                if _e194_ {
                                                    let _e195_ = (_e181_ + _e140_);
                                                    if (_e195_ >= _e143_) {
                                                        phi_482_ = type_20_(0f, 0f);
                                                    } else {
                                                        let _e197_ = select(6u, 3u, _e168_);
                                                        let _e198_ = (_e193_ < 12u);
                                                        if _e198_ {
                                                            phi_282_ = _e193_;
                                                        } else {
                                                            phi_282_ = (_e193_ - 12u);
                                                        }
                                                        let _e201_ = phi_282_;
                                                        let _e203_ = (_e201_ >> bitcast<u32>(2i));
                                                        let _e204_ = (_e201_ & 3u);
                                                        if _e198_ {
                                                            let _e205_ = (_e195_ < _e175_);
                                                            if _e205_ {
                                                                phi_383_ = type_20_(0f, 0f);
                                                                phi_384_ = type_20_();
                                                            } else {
                                                                let _e209_ = (((_e189_ * _e143_) + (_e195_ - _e175_)) * _e197_);
                                                                let _e210_ = (_e209_ + _e203_);
                                                                let _e211_ = (_e210_ < _e126_);
                                                                if _e211_ {
                                                                    if _e211_ {
                                                                    } else {
                                                                        phi_11903_ = true;
                                                                        break;
                                                                    }
                                                                    let _e214_ = l2_taps.member[_e210_];
                                                                    phi_309_ = _e214_;
                                                                } else {
                                                                    phi_309_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e216_ = phi_309_;
                                                                let _e217_ = (_e204_ & 3u);
                                                                switch bitcast<i32>(_e217_) {
                                                                    case 0: {
                                                                        phi_320_ = _e216_.x;
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_320_ = _e216_.y;
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_320_ = _e216_.z;
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_320_ = _e216_.w;
                                                                        break;
                                                                    }
                                                                }
                                                                let _e224_ = phi_320_;
                                                                if _e168_ {
                                                                    phi_349_ = 0f;
                                                                } else {
                                                                    let _e226_ = ((_e209_ + 3u) + _e203_);
                                                                    let _e227_ = (_e226_ < _e126_);
                                                                    if _e227_ {
                                                                        if _e227_ {
                                                                        } else {
                                                                            phi_11903_ = true;
                                                                            break;
                                                                        }
                                                                        let _e230_ = l2_taps.member[_e226_];
                                                                        phi_337_ = _e230_;
                                                                    } else {
                                                                        phi_337_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e232_ = phi_337_;
                                                                    switch bitcast<i32>(_e217_) {
                                                                        case 0: {
                                                                            phi_348_ = _e232_.x;
                                                                            break;
                                                                        }
                                                                        case 1: {
                                                                            phi_348_ = _e232_.y;
                                                                            break;
                                                                        }
                                                                        case 2: {
                                                                            phi_348_ = _e232_.z;
                                                                            break;
                                                                        }
                                                                        default: {
                                                                            phi_348_ = _e232_.w;
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e239_ = phi_348_;
                                                                    phi_349_ = _e239_;
                                                                }
                                                                let _e241_ = phi_349_;
                                                                let _e242_ = bitcast<u32>(_e224_);
                                                                let _e243_ = (_e242_ & 2139095040u);
                                                                if (_e243_ == 2139095040u) {
                                                                    phi_360_ = true;
                                                                } else {
                                                                    phi_360_ = (_e243_ == 0u);
                                                                }
                                                                let _e247_ = phi_360_;
                                                                let _e250_ = bitcast<u32>(_e241_);
                                                                let _e251_ = (_e250_ & 2139095040u);
                                                                if (_e251_ == 2139095040u) {
                                                                    phi_376_ = true;
                                                                } else {
                                                                    phi_376_ = (_e251_ == 0u);
                                                                }
                                                                let _e255_ = phi_376_;
                                                                phi_383_ = type_20_();
                                                                phi_384_ = type_20_(bitcast<f32>(select(_e242_, 0u, _e247_)), bitcast<f32>(select(_e250_, 0u, _e255_)));
                                                            }
                                                            let _e260_ = phi_383_;
                                                            let _e262_ = phi_384_;
                                                            phi_475_ = _e260_;
                                                            phi_476_ = _e262_;
                                                            phi_477_ = select(true, false, _e205_);
                                                        } else {
                                                            let _e266_ = (((_e189_ * _e143_) + _e195_) * _e197_);
                                                            let _e267_ = (_e266_ + _e203_);
                                                            let _e268_ = (_e267_ < _e128_);
                                                            if _e268_ {
                                                                if _e268_ {
                                                                } else {
                                                                    phi_11903_ = true;
                                                                    break;
                                                                }
                                                                let _e271_ = l4_taps.member[_e267_];
                                                                phi_401_ = _e271_;
                                                            } else {
                                                                phi_401_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e273_ = phi_401_;
                                                            let _e274_ = (_e204_ & 3u);
                                                            switch bitcast<i32>(_e274_) {
                                                                case 0: {
                                                                    phi_412_ = _e273_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_412_ = _e273_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_412_ = _e273_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_412_ = _e273_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e281_ = phi_412_;
                                                            if _e168_ {
                                                                phi_441_ = 0f;
                                                            } else {
                                                                let _e283_ = ((_e266_ + 3u) + _e203_);
                                                                let _e284_ = (_e283_ < _e128_);
                                                                if _e284_ {
                                                                    if _e284_ {
                                                                    } else {
                                                                        phi_11903_ = true;
                                                                        break;
                                                                    }
                                                                    let _e287_ = l4_taps.member[_e283_];
                                                                    phi_429_ = _e287_;
                                                                } else {
                                                                    phi_429_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e289_ = phi_429_;
                                                                switch bitcast<i32>(_e274_) {
                                                                    case 0: {
                                                                        phi_440_ = _e289_.x;
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_440_ = _e289_.y;
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_440_ = _e289_.z;
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_440_ = _e289_.w;
                                                                        break;
                                                                    }
                                                                }
                                                                let _e296_ = phi_440_;
                                                                phi_441_ = _e296_;
                                                            }
                                                            let _e298_ = phi_441_;
                                                            let _e299_ = bitcast<u32>(_e281_);
                                                            let _e300_ = (_e299_ & 2139095040u);
                                                            if (_e300_ == 2139095040u) {
                                                                phi_452_ = true;
                                                            } else {
                                                                phi_452_ = (_e300_ == 0u);
                                                            }
                                                            let _e304_ = phi_452_;
                                                            let _e307_ = bitcast<u32>(_e298_);
                                                            let _e308_ = (_e307_ & 2139095040u);
                                                            if (_e308_ == 2139095040u) {
                                                                phi_468_ = true;
                                                            } else {
                                                                phi_468_ = (_e308_ == 0u);
                                                            }
                                                            let _e312_ = phi_468_;
                                                            phi_475_ = type_20_();
                                                            phi_476_ = type_20_(bitcast<f32>(select(_e299_, 0u, _e304_)), bitcast<f32>(select(_e307_, 0u, _e312_)));
                                                            phi_477_ = true;
                                                        }
                                                        let _e317_ = phi_475_;
                                                        let _e319_ = phi_476_;
                                                        let _e321_ = phi_477_;
                                                        if _e321_ {
                                                            phi_481_ = _e319_;
                                                        } else {
                                                            phi_481_ = _e317_;
                                                        }
                                                        let _e323_ = phi_481_;
                                                        phi_482_ = _e323_;
                                                    }
                                                    let _e325_ = phi_482_;
                                                    let _e328_ = (64u + _e140_);
                                                    let _e329_ = (_e328_ < 320u);
                                                    if _e329_ {
                                                    } else {
                                                        phi_11903_ = true;
                                                        break;
                                                    }
                                                    buf_l[_e328_] = _e325_.member;
                                                    if _e168_ {
                                                    } else {
                                                        if _e329_ {
                                                        } else {
                                                            phi_11903_ = true;
                                                            break;
                                                        }
                                                        buf_r[_e328_] = _e325_.member_1_;
                                                    }
                                                    if _e176_ {
                                                        if (_e140_ < 64u) {
                                                            if (_e195_ >= 64u) {
                                                                let _e334_ = (_e195_ - 64u);
                                                                if (_e334_ >= _e143_) {
                                                                    phi_730_ = type_20_(0f, 0f);
                                                                } else {
                                                                    let _e336_ = select(6u, 3u, _e168_);
                                                                    let _e337_ = (_e193_ < 12u);
                                                                    if _e337_ {
                                                                        phi_530_ = _e193_;
                                                                    } else {
                                                                        phi_530_ = (_e193_ - 12u);
                                                                    }
                                                                    let _e340_ = phi_530_;
                                                                    let _e342_ = (_e340_ >> bitcast<u32>(2i));
                                                                    let _e343_ = (_e340_ & 3u);
                                                                    if _e337_ {
                                                                        let _e344_ = (_e334_ < _e175_);
                                                                        if _e344_ {
                                                                            phi_631_ = type_20_(0f, 0f);
                                                                            phi_632_ = type_20_();
                                                                        } else {
                                                                            let _e348_ = (((_e189_ * _e143_) + (_e334_ - _e175_)) * _e336_);
                                                                            let _e349_ = (_e348_ + _e342_);
                                                                            let _e350_ = (_e349_ < _e126_);
                                                                            if _e350_ {
                                                                                if _e350_ {
                                                                                } else {
                                                                                    phi_11903_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e353_ = l2_taps.member[_e349_];
                                                                                phi_557_ = _e353_;
                                                                            } else {
                                                                                phi_557_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e355_ = phi_557_;
                                                                            let _e356_ = (_e343_ & 3u);
                                                                            switch bitcast<i32>(_e356_) {
                                                                                case 0: {
                                                                                    phi_568_ = _e355_.x;
                                                                                    break;
                                                                                }
                                                                                case 1: {
                                                                                    phi_568_ = _e355_.y;
                                                                                    break;
                                                                                }
                                                                                case 2: {
                                                                                    phi_568_ = _e355_.z;
                                                                                    break;
                                                                                }
                                                                                default: {
                                                                                    phi_568_ = _e355_.w;
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e363_ = phi_568_;
                                                                            if _e168_ {
                                                                                phi_597_ = 0f;
                                                                            } else {
                                                                                let _e365_ = ((_e348_ + 3u) + _e342_);
                                                                                let _e366_ = (_e365_ < _e126_);
                                                                                if _e366_ {
                                                                                    if _e366_ {
                                                                                    } else {
                                                                                        phi_11903_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e369_ = l2_taps.member[_e365_];
                                                                                    phi_585_ = _e369_;
                                                                                } else {
                                                                                    phi_585_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e371_ = phi_585_;
                                                                                switch bitcast<i32>(_e356_) {
                                                                                    case 0: {
                                                                                        phi_596_ = _e371_.x;
                                                                                        break;
                                                                                    }
                                                                                    case 1: {
                                                                                        phi_596_ = _e371_.y;
                                                                                        break;
                                                                                    }
                                                                                    case 2: {
                                                                                        phi_596_ = _e371_.z;
                                                                                        break;
                                                                                    }
                                                                                    default: {
                                                                                        phi_596_ = _e371_.w;
                                                                                        break;
                                                                                    }
                                                                                }
                                                                                let _e378_ = phi_596_;
                                                                                phi_597_ = _e378_;
                                                                            }
                                                                            let _e380_ = phi_597_;
                                                                            let _e381_ = bitcast<u32>(_e363_);
                                                                            let _e382_ = (_e381_ & 2139095040u);
                                                                            if (_e382_ == 2139095040u) {
                                                                                phi_608_ = true;
                                                                            } else {
                                                                                phi_608_ = (_e382_ == 0u);
                                                                            }
                                                                            let _e386_ = phi_608_;
                                                                            let _e389_ = bitcast<u32>(_e380_);
                                                                            let _e390_ = (_e389_ & 2139095040u);
                                                                            if (_e390_ == 2139095040u) {
                                                                                phi_624_ = true;
                                                                            } else {
                                                                                phi_624_ = (_e390_ == 0u);
                                                                            }
                                                                            let _e394_ = phi_624_;
                                                                            phi_631_ = type_20_();
                                                                            phi_632_ = type_20_(bitcast<f32>(select(_e381_, 0u, _e386_)), bitcast<f32>(select(_e389_, 0u, _e394_)));
                                                                        }
                                                                        let _e399_ = phi_631_;
                                                                        let _e401_ = phi_632_;
                                                                        phi_723_ = _e399_;
                                                                        phi_724_ = _e401_;
                                                                        phi_725_ = select(true, false, _e344_);
                                                                    } else {
                                                                        let _e405_ = (((_e189_ * _e143_) + _e334_) * _e336_);
                                                                        let _e406_ = (_e405_ + _e342_);
                                                                        let _e407_ = (_e406_ < _e128_);
                                                                        if _e407_ {
                                                                            if _e407_ {
                                                                            } else {
                                                                                phi_11903_ = true;
                                                                                break;
                                                                            }
                                                                            let _e410_ = l4_taps.member[_e406_];
                                                                            phi_649_ = _e410_;
                                                                        } else {
                                                                            phi_649_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e412_ = phi_649_;
                                                                        let _e413_ = (_e343_ & 3u);
                                                                        switch bitcast<i32>(_e413_) {
                                                                            case 0: {
                                                                                phi_660_ = _e412_.x;
                                                                                break;
                                                                            }
                                                                            case 1: {
                                                                                phi_660_ = _e412_.y;
                                                                                break;
                                                                            }
                                                                            case 2: {
                                                                                phi_660_ = _e412_.z;
                                                                                break;
                                                                            }
                                                                            default: {
                                                                                phi_660_ = _e412_.w;
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e420_ = phi_660_;
                                                                        if _e168_ {
                                                                            phi_689_ = 0f;
                                                                        } else {
                                                                            let _e422_ = ((_e405_ + 3u) + _e342_);
                                                                            let _e423_ = (_e422_ < _e128_);
                                                                            if _e423_ {
                                                                                if _e423_ {
                                                                                } else {
                                                                                    phi_11903_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e426_ = l4_taps.member[_e422_];
                                                                                phi_677_ = _e426_;
                                                                            } else {
                                                                                phi_677_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e428_ = phi_677_;
                                                                            switch bitcast<i32>(_e413_) {
                                                                                case 0: {
                                                                                    phi_688_ = _e428_.x;
                                                                                    break;
                                                                                }
                                                                                case 1: {
                                                                                    phi_688_ = _e428_.y;
                                                                                    break;
                                                                                }
                                                                                case 2: {
                                                                                    phi_688_ = _e428_.z;
                                                                                    break;
                                                                                }
                                                                                default: {
                                                                                    phi_688_ = _e428_.w;
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e435_ = phi_688_;
                                                                            phi_689_ = _e435_;
                                                                        }
                                                                        let _e437_ = phi_689_;
                                                                        let _e438_ = bitcast<u32>(_e420_);
                                                                        let _e439_ = (_e438_ & 2139095040u);
                                                                        if (_e439_ == 2139095040u) {
                                                                            phi_700_ = true;
                                                                        } else {
                                                                            phi_700_ = (_e439_ == 0u);
                                                                        }
                                                                        let _e443_ = phi_700_;
                                                                        let _e446_ = bitcast<u32>(_e437_);
                                                                        let _e447_ = (_e446_ & 2139095040u);
                                                                        if (_e447_ == 2139095040u) {
                                                                            phi_716_ = true;
                                                                        } else {
                                                                            phi_716_ = (_e447_ == 0u);
                                                                        }
                                                                        let _e451_ = phi_716_;
                                                                        phi_723_ = type_20_();
                                                                        phi_724_ = type_20_(bitcast<f32>(select(_e438_, 0u, _e443_)), bitcast<f32>(select(_e446_, 0u, _e451_)));
                                                                        phi_725_ = true;
                                                                    }
                                                                    let _e456_ = phi_723_;
                                                                    let _e458_ = phi_724_;
                                                                    let _e460_ = phi_725_;
                                                                    if _e460_ {
                                                                        phi_729_ = _e458_;
                                                                    } else {
                                                                        phi_729_ = _e456_;
                                                                    }
                                                                    let _e462_ = phi_729_;
                                                                    phi_730_ = _e462_;
                                                                }
                                                                let _e464_ = phi_730_;
                                                                phi_735_ = _e464_;
                                                            } else {
                                                                phi_735_ = type_20_(0f, 0f);
                                                            }
                                                            let _e466_ = phi_735_;
                                                            let _e469_ = (_e140_ < 320u);
                                                            if _e469_ {
                                                            } else {
                                                                phi_11903_ = true;
                                                                break;
                                                            }
                                                            buf_l[_e140_] = _e466_.member;
                                                            if _e168_ {
                                                            } else {
                                                                if _e469_ {
                                                                } else {
                                                                    phi_11903_ = true;
                                                                    break;
                                                                }
                                                                buf_r[_e140_] = _e466_.member_1_;
                                                            }
                                                        }
                                                    }
                                                    workgroupBarrier();
                                                    let _e473_ = ((_e123_.y * 24u) + _e193_);
                                                    if _e176_ {
                                                        if (_e140_ < 128u) {
                                                            let _e477_ = ((_e181_ >> bitcast<u32>(1i)) + _e140_);
                                                            if (_e477_ < _e146_) {
                                                                let _e480_ = (_e140_ << bitcast<u32>(1i));
                                                                let _e481_ = (64u + _e480_);
                                                                let _e482_ = (_e173_ == 1u);
                                                                if _e482_ {
                                                                    local_29_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                    let _e483_ = (_e480_ + 49u);
                                                                    if (_e483_ < 320u) {
                                                                    } else {
                                                                        phi_11903_ = true;
                                                                        break;
                                                                    }
                                                                    let _e486_ = buf_l[_e483_];
                                                                    let _e489_ = local_29_[0];
                                                                    if (_e481_ < 320u) {
                                                                    } else {
                                                                        phi_11903_ = true;
                                                                        break;
                                                                    }
                                                                    let _e492_ = buf_l[_e481_];
                                                                    let _e493_ = (_e480_ + 34u);
                                                                    if (_e493_ < 320u) {
                                                                    } else {
                                                                        phi_11903_ = true;
                                                                        break;
                                                                    }
                                                                    let _e496_ = buf_l[_e493_];
                                                                    phi_804_ = 1u;
                                                                    phi_807_ = ((0.5f * _e486_) + (_e489_ * (_e492_ + _e496_)));
                                                                    loop {
                                                                        let _e501_ = phi_804_;
                                                                        let _e503_ = phi_807_;
                                                                        local_32_ = _e503_;
                                                                        let _e504_ = (_e501_ < 8u);
                                                                        if _e504_ {
                                                                            if _e504_ {
                                                                            } else {
                                                                                phi_11879_ = true;
                                                                                break;
                                                                            }
                                                                            let _e506_ = local_29_[_e501_];
                                                                            let _e507_ = (2u * _e501_);
                                                                            let _e508_ = (_e481_ - _e507_);
                                                                            if (_e508_ < 320u) {
                                                                            } else {
                                                                                phi_11879_ = true;
                                                                                break;
                                                                            }
                                                                            let _e511_ = buf_l[_e508_];
                                                                            let _e513_ = (_e481_ - (30u - _e507_));
                                                                            if (_e513_ < 320u) {
                                                                            } else {
                                                                                phi_11879_ = true;
                                                                                break;
                                                                            }
                                                                            let _e516_ = buf_l[_e513_];
                                                                            phi_805_ = (_e501_ + 1u);
                                                                            phi_808_ = (_e503_ + (_e506_ * (_e511_ + _e516_)));
                                                                        } else {
                                                                            phi_805_ = u32();
                                                                            phi_808_ = f32();
                                                                        }
                                                                        let _e522_ = phi_805_;
                                                                        let _e524_ = phi_808_;
                                                                        phi_804_ = _e522_;
                                                                        phi_807_ = _e524_;
                                                                        phi_11879_ = _e191_;
                                                                        if !(_e504_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e527_ = phi_11879_;
                                                                    phi_11903_ = _e527_;
                                                                    if _e527_ {
                                                                        break;
                                                                    }
                                                                    let _e529_ = local_32_;
                                                                    let _e530_ = bitcast<u32>(_e529_);
                                                                    let _e531_ = (_e530_ & 2139095040u);
                                                                    if (_e531_ == 2139095040u) {
                                                                        phi_855_ = true;
                                                                    } else {
                                                                        phi_855_ = (_e531_ == 0u);
                                                                    }
                                                                    let _e535_ = phi_855_;
                                                                    phi_11886_ = _e527_;
                                                                    phi_1068_ = bitcast<f32>(select(_e530_, 0u, _e535_));
                                                                } else {
                                                                    if (_e173_ == 2u) {
                                                                        local_30_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                        let _e539_ = (_e480_ + 33u);
                                                                        if (_e539_ < 320u) {
                                                                        } else {
                                                                            phi_11903_ = true;
                                                                            break;
                                                                        }
                                                                        let _e542_ = buf_l[_e539_];
                                                                        let _e545_ = local_30_[0];
                                                                        if (_e481_ < 320u) {
                                                                        } else {
                                                                            phi_11903_ = true;
                                                                            break;
                                                                        }
                                                                        let _e548_ = buf_l[_e481_];
                                                                        let _e549_ = (_e480_ + 2u);
                                                                        if (_e549_ < 320u) {
                                                                        } else {
                                                                            phi_11903_ = true;
                                                                            break;
                                                                        }
                                                                        let _e552_ = buf_l[_e549_];
                                                                        phi_895_ = 1u;
                                                                        phi_898_ = ((0.5f * _e542_) + (_e545_ * (_e548_ + _e552_)));
                                                                        loop {
                                                                            let _e557_ = phi_895_;
                                                                            let _e559_ = phi_898_;
                                                                            local_33_ = _e559_;
                                                                            let _e560_ = (_e557_ < 16u);
                                                                            if _e560_ {
                                                                                if _e560_ {
                                                                                } else {
                                                                                    phi_11876_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e562_ = local_30_[_e557_];
                                                                                let _e563_ = (2u * _e557_);
                                                                                let _e564_ = (_e481_ - _e563_);
                                                                                if (_e564_ < 320u) {
                                                                                } else {
                                                                                    phi_11876_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e567_ = buf_l[_e564_];
                                                                                let _e569_ = (_e481_ - (62u - _e563_));
                                                                                if (_e569_ < 320u) {
                                                                                } else {
                                                                                    phi_11876_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e572_ = buf_l[_e569_];
                                                                                phi_896_ = (_e557_ + 1u);
                                                                                phi_899_ = (_e559_ + (_e562_ * (_e567_ + _e572_)));
                                                                            } else {
                                                                                phi_896_ = u32();
                                                                                phi_899_ = f32();
                                                                            }
                                                                            let _e578_ = phi_896_;
                                                                            let _e580_ = phi_899_;
                                                                            phi_895_ = _e578_;
                                                                            phi_898_ = _e580_;
                                                                            phi_11876_ = _e191_;
                                                                            if !(_e560_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e583_ = phi_11876_;
                                                                        phi_11903_ = _e583_;
                                                                        if _e583_ {
                                                                            break;
                                                                        }
                                                                        let _e585_ = local_33_;
                                                                        let _e586_ = bitcast<u32>(_e585_);
                                                                        let _e587_ = (_e586_ & 2139095040u);
                                                                        if (_e587_ == 2139095040u) {
                                                                            phi_946_ = true;
                                                                        } else {
                                                                            phi_946_ = (_e587_ == 0u);
                                                                        }
                                                                        let _e591_ = phi_946_;
                                                                        phi_11889_ = _e583_;
                                                                        phi_1067_ = bitcast<f32>(select(_e586_, 0u, _e591_));
                                                                    } else {
                                                                        if _e174_ {
                                                                            local_31_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                            let _e594_ = (_e480_ + 53u);
                                                                            if (_e594_ < 320u) {
                                                                            } else {
                                                                                phi_11903_ = true;
                                                                                break;
                                                                            }
                                                                            let _e597_ = buf_l[_e594_];
                                                                            let _e600_ = local_31_[0];
                                                                            if (_e481_ < 320u) {
                                                                            } else {
                                                                                phi_11903_ = true;
                                                                                break;
                                                                            }
                                                                            let _e603_ = buf_l[_e481_];
                                                                            let _e604_ = (_e480_ + 42u);
                                                                            if (_e604_ < 320u) {
                                                                            } else {
                                                                                phi_11903_ = true;
                                                                                break;
                                                                            }
                                                                            let _e607_ = buf_l[_e604_];
                                                                            phi_986_ = 1u;
                                                                            phi_989_ = ((0.5f * _e597_) + (_e600_ * (_e603_ + _e607_)));
                                                                            loop {
                                                                                let _e612_ = phi_986_;
                                                                                let _e614_ = phi_989_;
                                                                                local_34_ = _e614_;
                                                                                let _e615_ = (_e612_ < 6u);
                                                                                if _e615_ {
                                                                                    if _e615_ {
                                                                                    } else {
                                                                                        phi_11819_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e617_ = local_31_[_e612_];
                                                                                    let _e618_ = (2u * _e612_);
                                                                                    let _e619_ = (_e481_ - _e618_);
                                                                                    if (_e619_ < 320u) {
                                                                                    } else {
                                                                                        phi_11819_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e622_ = buf_l[_e619_];
                                                                                    let _e624_ = (_e481_ - (22u - _e618_));
                                                                                    if (_e624_ < 320u) {
                                                                                    } else {
                                                                                        phi_11819_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e627_ = buf_l[_e624_];
                                                                                    phi_987_ = (_e612_ + 1u);
                                                                                    phi_990_ = (_e614_ + (_e617_ * (_e622_ + _e627_)));
                                                                                } else {
                                                                                    phi_987_ = u32();
                                                                                    phi_990_ = f32();
                                                                                }
                                                                                let _e633_ = phi_987_;
                                                                                let _e635_ = phi_990_;
                                                                                phi_986_ = _e633_;
                                                                                phi_989_ = _e635_;
                                                                                phi_11819_ = _e191_;
                                                                                if !(_e615_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e638_ = phi_11819_;
                                                                            phi_11903_ = _e638_;
                                                                            if _e638_ {
                                                                                break;
                                                                            }
                                                                            let _e640_ = local_34_;
                                                                            let _e641_ = bitcast<u32>(_e640_);
                                                                            let _e642_ = (_e641_ & 2139095040u);
                                                                            if (_e642_ == 2139095040u) {
                                                                                phi_1037_ = true;
                                                                            } else {
                                                                                phi_1037_ = (_e642_ == 0u);
                                                                            }
                                                                            let _e646_ = phi_1037_;
                                                                            phi_11892_ = _e638_;
                                                                            phi_1066_ = bitcast<f32>(select(_e641_, 0u, _e646_));
                                                                        } else {
                                                                            if (_e481_ < 320u) {
                                                                            } else {
                                                                                phi_11903_ = true;
                                                                                break;
                                                                            }
                                                                            let _e651_ = buf_l[_e481_];
                                                                            let _e652_ = bitcast<u32>(_e651_);
                                                                            let _e653_ = (_e652_ & 2139095040u);
                                                                            if (_e653_ == 2139095040u) {
                                                                                phi_1060_ = true;
                                                                            } else {
                                                                                phi_1060_ = (_e653_ == 0u);
                                                                            }
                                                                            let _e657_ = phi_1060_;
                                                                            phi_11892_ = _e191_;
                                                                            phi_1066_ = bitcast<f32>(select(_e652_, 0u, _e657_));
                                                                        }
                                                                        let _e661_ = phi_11892_;
                                                                        let _e663_ = phi_1066_;
                                                                        phi_11889_ = _e661_;
                                                                        phi_1067_ = _e663_;
                                                                    }
                                                                    let _e665_ = phi_11889_;
                                                                    let _e667_ = phi_1067_;
                                                                    phi_11886_ = _e665_;
                                                                    phi_1068_ = _e667_;
                                                                }
                                                                let _e669_ = phi_11886_;
                                                                let _e671_ = phi_1068_;
                                                                let _e674_ = ((_e186_ + (_e473_ * _e146_)) + _e477_);
                                                                let _e675_ = (_e674_ < _e134_);
                                                                if _e675_ {
                                                                    if _e675_ {
                                                                    } else {
                                                                        phi_11903_ = true;
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e674_] = _e671_;
                                                                }
                                                                if _e168_ {
                                                                    phi_11908_ = _e669_;
                                                                } else {
                                                                    if _e482_ {
                                                                        local_26_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                        let _e678_ = (_e480_ + 49u);
                                                                        if (_e678_ < 320u) {
                                                                        } else {
                                                                            phi_11903_ = true;
                                                                            break;
                                                                        }
                                                                        let _e681_ = buf_r[_e678_];
                                                                        let _e684_ = local_26_[0];
                                                                        if (_e481_ < 320u) {
                                                                        } else {
                                                                            phi_11903_ = true;
                                                                            break;
                                                                        }
                                                                        let _e687_ = buf_r[_e481_];
                                                                        let _e688_ = (_e480_ + 34u);
                                                                        if (_e688_ < 320u) {
                                                                        } else {
                                                                            phi_11903_ = true;
                                                                            break;
                                                                        }
                                                                        let _e691_ = buf_r[_e688_];
                                                                        phi_1119_ = 1u;
                                                                        phi_1122_ = ((0.5f * _e681_) + (_e684_ * (_e687_ + _e691_)));
                                                                        loop {
                                                                            let _e696_ = phi_1119_;
                                                                            let _e698_ = phi_1122_;
                                                                            local_35_ = _e698_;
                                                                            let _e699_ = (_e696_ < 8u);
                                                                            if _e699_ {
                                                                                if _e699_ {
                                                                                } else {
                                                                                    phi_11900_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e701_ = local_26_[_e696_];
                                                                                let _e702_ = (2u * _e696_);
                                                                                let _e703_ = (_e481_ - _e702_);
                                                                                if (_e703_ < 320u) {
                                                                                } else {
                                                                                    phi_11900_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e706_ = buf_r[_e703_];
                                                                                let _e708_ = (_e481_ - (30u - _e702_));
                                                                                if (_e708_ < 320u) {
                                                                                } else {
                                                                                    phi_11900_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e711_ = buf_r[_e708_];
                                                                                phi_1120_ = (_e696_ + 1u);
                                                                                phi_1123_ = (_e698_ + (_e701_ * (_e706_ + _e711_)));
                                                                            } else {
                                                                                phi_1120_ = u32();
                                                                                phi_1123_ = f32();
                                                                            }
                                                                            let _e717_ = phi_1120_;
                                                                            let _e719_ = phi_1123_;
                                                                            phi_1119_ = _e717_;
                                                                            phi_1122_ = _e719_;
                                                                            phi_11900_ = _e669_;
                                                                            if !(_e699_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e722_ = phi_11900_;
                                                                        phi_11903_ = _e722_;
                                                                        if _e722_ {
                                                                            break;
                                                                        }
                                                                        let _e724_ = local_35_;
                                                                        let _e725_ = bitcast<u32>(_e724_);
                                                                        let _e726_ = (_e725_ & 2139095040u);
                                                                        if (_e726_ == 2139095040u) {
                                                                            phi_1170_ = true;
                                                                        } else {
                                                                            phi_1170_ = (_e726_ == 0u);
                                                                        }
                                                                        let _e730_ = phi_1170_;
                                                                        phi_11910_ = _e722_;
                                                                        phi_1383_ = bitcast<f32>(select(_e725_, 0u, _e730_));
                                                                    } else {
                                                                        if (_e173_ == 2u) {
                                                                            local_27_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                            let _e734_ = (_e480_ + 33u);
                                                                            if (_e734_ < 320u) {
                                                                            } else {
                                                                                phi_11903_ = true;
                                                                                break;
                                                                            }
                                                                            let _e737_ = buf_r[_e734_];
                                                                            let _e740_ = local_27_[0];
                                                                            if (_e481_ < 320u) {
                                                                            } else {
                                                                                phi_11903_ = true;
                                                                                break;
                                                                            }
                                                                            let _e743_ = buf_r[_e481_];
                                                                            let _e744_ = (_e480_ + 2u);
                                                                            if (_e744_ < 320u) {
                                                                            } else {
                                                                                phi_11903_ = true;
                                                                                break;
                                                                            }
                                                                            let _e747_ = buf_r[_e744_];
                                                                            phi_1210_ = 1u;
                                                                            phi_1213_ = ((0.5f * _e737_) + (_e740_ * (_e743_ + _e747_)));
                                                                            loop {
                                                                                let _e752_ = phi_1210_;
                                                                                let _e754_ = phi_1213_;
                                                                                local_36_ = _e754_;
                                                                                let _e755_ = (_e752_ < 16u);
                                                                                if _e755_ {
                                                                                    if _e755_ {
                                                                                    } else {
                                                                                        phi_11897_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e757_ = local_27_[_e752_];
                                                                                    let _e758_ = (2u * _e752_);
                                                                                    let _e759_ = (_e481_ - _e758_);
                                                                                    if (_e759_ < 320u) {
                                                                                    } else {
                                                                                        phi_11897_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e762_ = buf_r[_e759_];
                                                                                    let _e764_ = (_e481_ - (62u - _e758_));
                                                                                    if (_e764_ < 320u) {
                                                                                    } else {
                                                                                        phi_11897_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e767_ = buf_r[_e764_];
                                                                                    phi_1211_ = (_e752_ + 1u);
                                                                                    phi_1214_ = (_e754_ + (_e757_ * (_e762_ + _e767_)));
                                                                                } else {
                                                                                    phi_1211_ = u32();
                                                                                    phi_1214_ = f32();
                                                                                }
                                                                                let _e773_ = phi_1211_;
                                                                                let _e775_ = phi_1214_;
                                                                                phi_1210_ = _e773_;
                                                                                phi_1213_ = _e775_;
                                                                                phi_11897_ = _e669_;
                                                                                if !(_e755_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e778_ = phi_11897_;
                                                                            phi_11903_ = _e778_;
                                                                            if _e778_ {
                                                                                break;
                                                                            }
                                                                            let _e780_ = local_36_;
                                                                            let _e781_ = bitcast<u32>(_e780_);
                                                                            let _e782_ = (_e781_ & 2139095040u);
                                                                            if (_e782_ == 2139095040u) {
                                                                                phi_1261_ = true;
                                                                            } else {
                                                                                phi_1261_ = (_e782_ == 0u);
                                                                            }
                                                                            let _e786_ = phi_1261_;
                                                                            phi_11913_ = _e778_;
                                                                            phi_1382_ = bitcast<f32>(select(_e781_, 0u, _e786_));
                                                                        } else {
                                                                            if _e174_ {
                                                                                local_28_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                                let _e789_ = (_e480_ + 53u);
                                                                                if (_e789_ < 320u) {
                                                                                } else {
                                                                                    phi_11903_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e792_ = buf_r[_e789_];
                                                                                let _e795_ = local_28_[0];
                                                                                if (_e481_ < 320u) {
                                                                                } else {
                                                                                    phi_11903_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e798_ = buf_r[_e481_];
                                                                                let _e799_ = (_e480_ + 42u);
                                                                                if (_e799_ < 320u) {
                                                                                } else {
                                                                                    phi_11903_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e802_ = buf_r[_e799_];
                                                                                phi_1301_ = 1u;
                                                                                phi_1304_ = ((0.5f * _e792_) + (_e795_ * (_e798_ + _e802_)));
                                                                                loop {
                                                                                    let _e807_ = phi_1301_;
                                                                                    let _e809_ = phi_1304_;
                                                                                    local_37_ = _e809_;
                                                                                    let _e810_ = (_e807_ < 6u);
                                                                                    if _e810_ {
                                                                                        if _e810_ {
                                                                                        } else {
                                                                                            phi_11882_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e812_ = local_28_[_e807_];
                                                                                        let _e813_ = (2u * _e807_);
                                                                                        let _e814_ = (_e481_ - _e813_);
                                                                                        if (_e814_ < 320u) {
                                                                                        } else {
                                                                                            phi_11882_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e817_ = buf_r[_e814_];
                                                                                        let _e819_ = (_e481_ - (22u - _e813_));
                                                                                        if (_e819_ < 320u) {
                                                                                        } else {
                                                                                            phi_11882_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e822_ = buf_r[_e819_];
                                                                                        phi_1302_ = (_e807_ + 1u);
                                                                                        phi_1305_ = (_e809_ + (_e812_ * (_e817_ + _e822_)));
                                                                                    } else {
                                                                                        phi_1302_ = u32();
                                                                                        phi_1305_ = f32();
                                                                                    }
                                                                                    let _e828_ = phi_1302_;
                                                                                    let _e830_ = phi_1305_;
                                                                                    phi_1301_ = _e828_;
                                                                                    phi_1304_ = _e830_;
                                                                                    phi_11882_ = _e669_;
                                                                                    if !(_e810_) {
                                                                                        break;
                                                                                    }
                                                                                }
                                                                                let _e833_ = phi_11882_;
                                                                                phi_11903_ = _e833_;
                                                                                if _e833_ {
                                                                                    break;
                                                                                }
                                                                                let _e835_ = local_37_;
                                                                                let _e836_ = bitcast<u32>(_e835_);
                                                                                let _e837_ = (_e836_ & 2139095040u);
                                                                                if (_e837_ == 2139095040u) {
                                                                                    phi_1352_ = true;
                                                                                } else {
                                                                                    phi_1352_ = (_e837_ == 0u);
                                                                                }
                                                                                let _e841_ = phi_1352_;
                                                                                phi_11916_ = _e833_;
                                                                                phi_1381_ = bitcast<f32>(select(_e836_, 0u, _e841_));
                                                                            } else {
                                                                                if (_e481_ < 320u) {
                                                                                } else {
                                                                                    phi_11903_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e846_ = buf_r[_e481_];
                                                                                let _e847_ = bitcast<u32>(_e846_);
                                                                                let _e848_ = (_e847_ & 2139095040u);
                                                                                if (_e848_ == 2139095040u) {
                                                                                    phi_1375_ = true;
                                                                                } else {
                                                                                    phi_1375_ = (_e848_ == 0u);
                                                                                }
                                                                                let _e852_ = phi_1375_;
                                                                                phi_11916_ = _e669_;
                                                                                phi_1381_ = bitcast<f32>(select(_e847_, 0u, _e852_));
                                                                            }
                                                                            let _e856_ = phi_11916_;
                                                                            let _e858_ = phi_1381_;
                                                                            phi_11913_ = _e856_;
                                                                            phi_1382_ = _e858_;
                                                                        }
                                                                        let _e860_ = phi_11913_;
                                                                        let _e862_ = phi_1382_;
                                                                        phi_11910_ = _e860_;
                                                                        phi_1383_ = _e862_;
                                                                    }
                                                                    let _e864_ = phi_11910_;
                                                                    let _e866_ = phi_1383_;
                                                                    let _e870_ = ((_e186_ + ((_e163_ + _e473_) * _e146_)) + _e477_);
                                                                    let _e871_ = (_e870_ < _e134_);
                                                                    if _e871_ {
                                                                        if _e871_ {
                                                                        } else {
                                                                            phi_11903_ = true;
                                                                            break;
                                                                        }
                                                                        primary_out.member[_e870_] = _e866_;
                                                                    }
                                                                    phi_11908_ = _e864_;
                                                                }
                                                                let _e875_ = phi_11908_;
                                                                phi_11907_ = _e875_;
                                                            } else {
                                                                phi_11907_ = _e191_;
                                                            }
                                                            let _e877_ = phi_11907_;
                                                            phi_11906_ = _e877_;
                                                        } else {
                                                            phi_11906_ = _e191_;
                                                        }
                                                        let _e879_ = phi_11906_;
                                                        phi_11905_ = _e879_;
                                                    } else {
                                                        if (_e195_ < _e146_) {
                                                            let _e883_ = ((_e186_ + (_e473_ * _e146_)) + _e195_);
                                                            if _e329_ {
                                                            } else {
                                                                phi_11903_ = true;
                                                                break;
                                                            }
                                                            let _e884_ = buf_l[_e328_];
                                                            let _e885_ = (_e883_ < _e134_);
                                                            if _e885_ {
                                                                if _e885_ {
                                                                } else {
                                                                    phi_11903_ = true;
                                                                    break;
                                                                }
                                                                primary_out.member[_e883_] = _e884_;
                                                            }
                                                            if _e168_ {
                                                            } else {
                                                                let _e891_ = ((_e186_ + ((_e163_ + _e473_) * _e146_)) + _e195_);
                                                                if _e329_ {
                                                                } else {
                                                                    phi_11903_ = true;
                                                                    break;
                                                                }
                                                                let _e893_ = buf_r[_e328_];
                                                                let _e894_ = (_e891_ < _e134_);
                                                                if _e894_ {
                                                                    if _e894_ {
                                                                    } else {
                                                                        phi_11903_ = true;
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e891_] = _e893_;
                                                                }
                                                            }
                                                        }
                                                        phi_11905_ = _e191_;
                                                    }
                                                    let _e898_ = phi_11905_;
                                                    workgroupBarrier();
                                                    phi_11904_ = _e898_;
                                                    phi_259_ = (_e193_ + 1u);
                                                } else {
                                                    phi_11904_ = _e191_;
                                                    phi_259_ = u32();
                                                }
                                                let _e901_ = phi_11904_;
                                                let _e903_ = phi_259_;
                                                phi_11829_ = _e901_;
                                                phi_258_ = _e903_;
                                                phi_11903_ = _e901_;
                                                if !(_e194_) {
                                                    break;
                                                }
                                            }
                                            let _e906_ = phi_11903_;
                                            if _e906_ {
                                                break;
                                            }
                                        } else {
                                            if ((_e166_ & 2u) != 0u) {
                                                if (_e123_.y == _e149_) {
                                                    let _e908_ = (_e149_ * 24u);
                                                    let _e909_ = (_e181_ + _e140_);
                                                    if (_e909_ < _e143_) {
                                                        let _e912_ = ((_e123_.z * _e143_) + _e909_);
                                                        let _e913_ = (_e912_ < _e132_);
                                                        if _e913_ {
                                                            if _e913_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e916_ = dry_or_upstream_adj.member[_e912_];
                                                            phi_1476_ = _e916_;
                                                        } else {
                                                            phi_1476_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e918_ = phi_1476_;
                                                        phi_1477_ = _e918_;
                                                    } else {
                                                        phi_1477_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e920_ = phi_1477_;
                                                    let _e922_ = bitcast<u32>(_e920_.x);
                                                    let _e923_ = (_e922_ & 2139095040u);
                                                    if (_e923_ == 2139095040u) {
                                                        phi_1489_ = true;
                                                    } else {
                                                        phi_1489_ = (_e923_ == 0u);
                                                    }
                                                    let _e927_ = phi_1489_;
                                                    let _e930_ = (64u + _e140_);
                                                    let _e931_ = (_e930_ < 320u);
                                                    if _e931_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e930_] = bitcast<f32>(select(_e922_, 0u, _e927_));
                                                    if _e168_ {
                                                        phi_1522_ = 0f;
                                                    } else {
                                                        let _e934_ = bitcast<u32>(_e920_.y);
                                                        let _e935_ = (_e934_ & 2139095040u);
                                                        if (_e935_ == 2139095040u) {
                                                            phi_1516_ = true;
                                                        } else {
                                                            phi_1516_ = (_e935_ == 0u);
                                                        }
                                                        let _e939_ = phi_1516_;
                                                        phi_1522_ = bitcast<f32>(select(_e934_, 0u, _e939_));
                                                    }
                                                    let _e943_ = phi_1522_;
                                                    if _e931_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e930_] = _e943_;
                                                    if _e176_ {
                                                        if (_e140_ < 64u) {
                                                            if (_e909_ >= 64u) {
                                                                let _e947_ = (_e909_ - 64u);
                                                                if (_e947_ < _e143_) {
                                                                    let _e950_ = ((_e123_.z * _e143_) + _e947_);
                                                                    let _e951_ = (_e950_ < _e132_);
                                                                    if _e951_ {
                                                                        if _e951_ {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e954_ = dry_or_upstream_adj.member[_e950_];
                                                                        phi_1561_ = _e954_;
                                                                    } else {
                                                                        phi_1561_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e956_ = phi_1561_;
                                                                    phi_1562_ = _e956_;
                                                                } else {
                                                                    phi_1562_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e958_ = phi_1562_;
                                                                phi_1563_ = _e958_;
                                                            } else {
                                                                phi_1563_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e960_ = phi_1563_;
                                                            let _e962_ = bitcast<u32>(_e960_.x);
                                                            let _e963_ = (_e962_ & 2139095040u);
                                                            if (_e963_ == 2139095040u) {
                                                                phi_1575_ = true;
                                                            } else {
                                                                phi_1575_ = (_e963_ == 0u);
                                                            }
                                                            let _e967_ = phi_1575_;
                                                            let _e970_ = (_e140_ < 320u);
                                                            if _e970_ {
                                                            } else {
                                                                break;
                                                            }
                                                            buf_l[_e140_] = bitcast<f32>(select(_e962_, 0u, _e967_));
                                                            if _e168_ {
                                                                phi_1607_ = 0f;
                                                            } else {
                                                                let _e973_ = bitcast<u32>(_e960_.y);
                                                                let _e974_ = (_e973_ & 2139095040u);
                                                                if (_e974_ == 2139095040u) {
                                                                    phi_1601_ = true;
                                                                } else {
                                                                    phi_1601_ = (_e974_ == 0u);
                                                                }
                                                                let _e978_ = phi_1601_;
                                                                phi_1607_ = bitcast<f32>(select(_e973_, 0u, _e978_));
                                                            }
                                                            let _e982_ = phi_1607_;
                                                            if _e970_ {
                                                            } else {
                                                                break;
                                                            }
                                                            buf_r[_e140_] = _e982_;
                                                        }
                                                    }
                                                    workgroupBarrier();
                                                    if _e176_ {
                                                        if (_e140_ < 128u) {
                                                            let _e987_ = ((_e181_ >> bitcast<u32>(1i)) + _e140_);
                                                            if (_e987_ < _e146_) {
                                                                let _e990_ = (_e140_ << bitcast<u32>(1i));
                                                                let _e991_ = (64u + _e990_);
                                                                let _e992_ = (_e173_ == 1u);
                                                                if _e992_ {
                                                                    local_23_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                    let _e993_ = (_e990_ + 49u);
                                                                    if (_e993_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e996_ = buf_l[_e993_];
                                                                    let _e999_ = local_23_[0];
                                                                    if (_e991_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e1002_ = buf_l[_e991_];
                                                                    let _e1003_ = (_e990_ + 34u);
                                                                    if (_e1003_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e1006_ = buf_l[_e1003_];
                                                                    phi_1663_ = 1u;
                                                                    phi_1666_ = ((0.5f * _e996_) + (_e999_ * (_e1002_ + _e1006_)));
                                                                    loop {
                                                                        let _e1011_ = phi_1663_;
                                                                        let _e1013_ = phi_1666_;
                                                                        local_38_ = _e1013_;
                                                                        let _e1014_ = (_e1011_ < 8u);
                                                                        if _e1014_ {
                                                                            if _e1014_ {
                                                                            } else {
                                                                                phi_11796_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1016_ = local_23_[_e1011_];
                                                                            let _e1017_ = (2u * _e1011_);
                                                                            let _e1018_ = (_e991_ - _e1017_);
                                                                            if (_e1018_ < 320u) {
                                                                            } else {
                                                                                phi_11796_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1021_ = buf_l[_e1018_];
                                                                            let _e1023_ = (_e991_ - (30u - _e1017_));
                                                                            if (_e1023_ < 320u) {
                                                                            } else {
                                                                                phi_11796_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1026_ = buf_l[_e1023_];
                                                                            phi_1664_ = (_e1011_ + 1u);
                                                                            phi_1667_ = (_e1013_ + (_e1016_ * (_e1021_ + _e1026_)));
                                                                        } else {
                                                                            phi_1664_ = u32();
                                                                            phi_1667_ = f32();
                                                                        }
                                                                        let _e1032_ = phi_1664_;
                                                                        let _e1034_ = phi_1667_;
                                                                        phi_1663_ = _e1032_;
                                                                        phi_1666_ = _e1034_;
                                                                        phi_11796_ = false;
                                                                        if !(_e1014_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e1037_ = phi_11796_;
                                                                    if _e1037_ {
                                                                        break;
                                                                    }
                                                                    let _e1039_ = local_38_;
                                                                    let _e1040_ = bitcast<u32>(_e1039_);
                                                                    let _e1041_ = (_e1040_ & 2139095040u);
                                                                    if (_e1041_ == 2139095040u) {
                                                                        phi_1714_ = true;
                                                                    } else {
                                                                        phi_1714_ = (_e1041_ == 0u);
                                                                    }
                                                                    let _e1045_ = phi_1714_;
                                                                    phi_11802_ = _e1037_;
                                                                    phi_1927_ = bitcast<f32>(select(_e1040_, 0u, _e1045_));
                                                                } else {
                                                                    if (_e173_ == 2u) {
                                                                        local_24_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                        let _e1049_ = (_e990_ + 33u);
                                                                        if (_e1049_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1052_ = buf_l[_e1049_];
                                                                        let _e1055_ = local_24_[0];
                                                                        if (_e991_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1058_ = buf_l[_e991_];
                                                                        let _e1059_ = (_e990_ + 2u);
                                                                        if (_e1059_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1062_ = buf_l[_e1059_];
                                                                        phi_1754_ = 1u;
                                                                        phi_1757_ = ((0.5f * _e1052_) + (_e1055_ * (_e1058_ + _e1062_)));
                                                                        loop {
                                                                            let _e1067_ = phi_1754_;
                                                                            let _e1069_ = phi_1757_;
                                                                            local_39_ = _e1069_;
                                                                            let _e1070_ = (_e1067_ < 16u);
                                                                            if _e1070_ {
                                                                                if _e1070_ {
                                                                                } else {
                                                                                    phi_11793_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1072_ = local_24_[_e1067_];
                                                                                let _e1073_ = (2u * _e1067_);
                                                                                let _e1074_ = (_e991_ - _e1073_);
                                                                                if (_e1074_ < 320u) {
                                                                                } else {
                                                                                    phi_11793_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1077_ = buf_l[_e1074_];
                                                                                let _e1079_ = (_e991_ - (62u - _e1073_));
                                                                                if (_e1079_ < 320u) {
                                                                                } else {
                                                                                    phi_11793_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1082_ = buf_l[_e1079_];
                                                                                phi_1755_ = (_e1067_ + 1u);
                                                                                phi_1758_ = (_e1069_ + (_e1072_ * (_e1077_ + _e1082_)));
                                                                            } else {
                                                                                phi_1755_ = u32();
                                                                                phi_1758_ = f32();
                                                                            }
                                                                            let _e1088_ = phi_1755_;
                                                                            let _e1090_ = phi_1758_;
                                                                            phi_1754_ = _e1088_;
                                                                            phi_1757_ = _e1090_;
                                                                            phi_11793_ = false;
                                                                            if !(_e1070_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e1093_ = phi_11793_;
                                                                        if _e1093_ {
                                                                            break;
                                                                        }
                                                                        let _e1095_ = local_39_;
                                                                        let _e1096_ = bitcast<u32>(_e1095_);
                                                                        let _e1097_ = (_e1096_ & 2139095040u);
                                                                        if (_e1097_ == 2139095040u) {
                                                                            phi_1805_ = true;
                                                                        } else {
                                                                            phi_1805_ = (_e1097_ == 0u);
                                                                        }
                                                                        let _e1101_ = phi_1805_;
                                                                        phi_11805_ = _e1093_;
                                                                        phi_1926_ = bitcast<f32>(select(_e1096_, 0u, _e1101_));
                                                                    } else {
                                                                        if _e174_ {
                                                                            local_25_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                            let _e1104_ = (_e990_ + 53u);
                                                                            if (_e1104_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e1107_ = buf_l[_e1104_];
                                                                            let _e1110_ = local_25_[0];
                                                                            if (_e991_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e1113_ = buf_l[_e991_];
                                                                            let _e1114_ = (_e990_ + 42u);
                                                                            if (_e1114_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e1117_ = buf_l[_e1114_];
                                                                            phi_1845_ = 1u;
                                                                            phi_1848_ = ((0.5f * _e1107_) + (_e1110_ * (_e1113_ + _e1117_)));
                                                                            loop {
                                                                                let _e1122_ = phi_1845_;
                                                                                let _e1124_ = phi_1848_;
                                                                                local_40_ = _e1124_;
                                                                                let _e1125_ = (_e1122_ < 6u);
                                                                                if _e1125_ {
                                                                                    if _e1125_ {
                                                                                    } else {
                                                                                        phi_11771_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1127_ = local_25_[_e1122_];
                                                                                    let _e1128_ = (2u * _e1122_);
                                                                                    let _e1129_ = (_e991_ - _e1128_);
                                                                                    if (_e1129_ < 320u) {
                                                                                    } else {
                                                                                        phi_11771_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1132_ = buf_l[_e1129_];
                                                                                    let _e1134_ = (_e991_ - (22u - _e1128_));
                                                                                    if (_e1134_ < 320u) {
                                                                                    } else {
                                                                                        phi_11771_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1137_ = buf_l[_e1134_];
                                                                                    phi_1846_ = (_e1122_ + 1u);
                                                                                    phi_1849_ = (_e1124_ + (_e1127_ * (_e1132_ + _e1137_)));
                                                                                } else {
                                                                                    phi_1846_ = u32();
                                                                                    phi_1849_ = f32();
                                                                                }
                                                                                let _e1143_ = phi_1846_;
                                                                                let _e1145_ = phi_1849_;
                                                                                phi_1845_ = _e1143_;
                                                                                phi_1848_ = _e1145_;
                                                                                phi_11771_ = false;
                                                                                if !(_e1125_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e1148_ = phi_11771_;
                                                                            if _e1148_ {
                                                                                break;
                                                                            }
                                                                            let _e1150_ = local_40_;
                                                                            let _e1151_ = bitcast<u32>(_e1150_);
                                                                            let _e1152_ = (_e1151_ & 2139095040u);
                                                                            if (_e1152_ == 2139095040u) {
                                                                                phi_1896_ = true;
                                                                            } else {
                                                                                phi_1896_ = (_e1152_ == 0u);
                                                                            }
                                                                            let _e1156_ = phi_1896_;
                                                                            phi_11808_ = _e1148_;
                                                                            phi_1925_ = bitcast<f32>(select(_e1151_, 0u, _e1156_));
                                                                        } else {
                                                                            if (_e991_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e1161_ = buf_l[_e991_];
                                                                            let _e1162_ = bitcast<u32>(_e1161_);
                                                                            let _e1163_ = (_e1162_ & 2139095040u);
                                                                            if (_e1163_ == 2139095040u) {
                                                                                phi_1919_ = true;
                                                                            } else {
                                                                                phi_1919_ = (_e1163_ == 0u);
                                                                            }
                                                                            let _e1167_ = phi_1919_;
                                                                            phi_11808_ = false;
                                                                            phi_1925_ = bitcast<f32>(select(_e1162_, 0u, _e1167_));
                                                                        }
                                                                        let _e1171_ = phi_11808_;
                                                                        let _e1173_ = phi_1925_;
                                                                        phi_11805_ = _e1171_;
                                                                        phi_1926_ = _e1173_;
                                                                    }
                                                                    let _e1175_ = phi_11805_;
                                                                    let _e1177_ = phi_1926_;
                                                                    phi_11802_ = _e1175_;
                                                                    phi_1927_ = _e1177_;
                                                                }
                                                                let _e1179_ = phi_11802_;
                                                                let _e1181_ = phi_1927_;
                                                                if _e168_ {
                                                                    phi_2230_ = 0f;
                                                                } else {
                                                                    if _e992_ {
                                                                        local_20_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                        let _e1182_ = (_e990_ + 49u);
                                                                        if (_e1182_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1185_ = buf_r[_e1182_];
                                                                        let _e1188_ = local_20_[0];
                                                                        if (_e991_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1191_ = buf_r[_e991_];
                                                                        let _e1192_ = (_e990_ + 34u);
                                                                        if (_e1192_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1195_ = buf_r[_e1192_];
                                                                        phi_1965_ = 1u;
                                                                        phi_1968_ = ((0.5f * _e1185_) + (_e1188_ * (_e1191_ + _e1195_)));
                                                                        loop {
                                                                            let _e1200_ = phi_1965_;
                                                                            let _e1202_ = phi_1968_;
                                                                            local_41_ = _e1202_;
                                                                            let _e1203_ = (_e1200_ < 8u);
                                                                            if _e1203_ {
                                                                                if _e1203_ {
                                                                                } else {
                                                                                    phi_11816_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1205_ = local_20_[_e1200_];
                                                                                let _e1206_ = (2u * _e1200_);
                                                                                let _e1207_ = (_e991_ - _e1206_);
                                                                                if (_e1207_ < 320u) {
                                                                                } else {
                                                                                    phi_11816_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1210_ = buf_r[_e1207_];
                                                                                let _e1212_ = (_e991_ - (30u - _e1206_));
                                                                                if (_e1212_ < 320u) {
                                                                                } else {
                                                                                    phi_11816_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1215_ = buf_r[_e1212_];
                                                                                phi_1966_ = (_e1200_ + 1u);
                                                                                phi_1969_ = (_e1202_ + (_e1205_ * (_e1210_ + _e1215_)));
                                                                            } else {
                                                                                phi_1966_ = u32();
                                                                                phi_1969_ = f32();
                                                                            }
                                                                            let _e1221_ = phi_1966_;
                                                                            let _e1223_ = phi_1969_;
                                                                            phi_1965_ = _e1221_;
                                                                            phi_1968_ = _e1223_;
                                                                            phi_11816_ = _e1179_;
                                                                            if !(_e1203_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e1226_ = phi_11816_;
                                                                        if _e1226_ {
                                                                            break;
                                                                        }
                                                                        let _e1228_ = local_41_;
                                                                        let _e1229_ = bitcast<u32>(_e1228_);
                                                                        let _e1230_ = (_e1229_ & 2139095040u);
                                                                        if (_e1230_ == 2139095040u) {
                                                                            phi_2016_ = true;
                                                                        } else {
                                                                            phi_2016_ = (_e1230_ == 0u);
                                                                        }
                                                                        let _e1234_ = phi_2016_;
                                                                        phi_2229_ = bitcast<f32>(select(_e1229_, 0u, _e1234_));
                                                                    } else {
                                                                        if (_e173_ == 2u) {
                                                                            local_21_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                            let _e1238_ = (_e990_ + 33u);
                                                                            if (_e1238_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e1241_ = buf_r[_e1238_];
                                                                            let _e1244_ = local_21_[0];
                                                                            if (_e991_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e1247_ = buf_r[_e991_];
                                                                            let _e1248_ = (_e990_ + 2u);
                                                                            if (_e1248_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e1251_ = buf_r[_e1248_];
                                                                            phi_2056_ = 1u;
                                                                            phi_2059_ = ((0.5f * _e1241_) + (_e1244_ * (_e1247_ + _e1251_)));
                                                                            loop {
                                                                                let _e1256_ = phi_2056_;
                                                                                let _e1258_ = phi_2059_;
                                                                                local_42_ = _e1258_;
                                                                                let _e1259_ = (_e1256_ < 16u);
                                                                                if _e1259_ {
                                                                                    if _e1259_ {
                                                                                    } else {
                                                                                        phi_11813_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1261_ = local_21_[_e1256_];
                                                                                    let _e1262_ = (2u * _e1256_);
                                                                                    let _e1263_ = (_e991_ - _e1262_);
                                                                                    if (_e1263_ < 320u) {
                                                                                    } else {
                                                                                        phi_11813_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1266_ = buf_r[_e1263_];
                                                                                    let _e1268_ = (_e991_ - (62u - _e1262_));
                                                                                    if (_e1268_ < 320u) {
                                                                                    } else {
                                                                                        phi_11813_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1271_ = buf_r[_e1268_];
                                                                                    phi_2057_ = (_e1256_ + 1u);
                                                                                    phi_2060_ = (_e1258_ + (_e1261_ * (_e1266_ + _e1271_)));
                                                                                } else {
                                                                                    phi_2057_ = u32();
                                                                                    phi_2060_ = f32();
                                                                                }
                                                                                let _e1277_ = phi_2057_;
                                                                                let _e1279_ = phi_2060_;
                                                                                phi_2056_ = _e1277_;
                                                                                phi_2059_ = _e1279_;
                                                                                phi_11813_ = _e1179_;
                                                                                if !(_e1259_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e1282_ = phi_11813_;
                                                                            if _e1282_ {
                                                                                break;
                                                                            }
                                                                            let _e1284_ = local_42_;
                                                                            let _e1285_ = bitcast<u32>(_e1284_);
                                                                            let _e1286_ = (_e1285_ & 2139095040u);
                                                                            if (_e1286_ == 2139095040u) {
                                                                                phi_2107_ = true;
                                                                            } else {
                                                                                phi_2107_ = (_e1286_ == 0u);
                                                                            }
                                                                            let _e1290_ = phi_2107_;
                                                                            phi_2228_ = bitcast<f32>(select(_e1285_, 0u, _e1290_));
                                                                        } else {
                                                                            if _e174_ {
                                                                                local_22_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                                let _e1293_ = (_e990_ + 53u);
                                                                                if (_e1293_ < 320u) {
                                                                                } else {
                                                                                    break;
                                                                                }
                                                                                let _e1296_ = buf_r[_e1293_];
                                                                                let _e1299_ = local_22_[0];
                                                                                if (_e991_ < 320u) {
                                                                                } else {
                                                                                    break;
                                                                                }
                                                                                let _e1302_ = buf_r[_e991_];
                                                                                let _e1303_ = (_e990_ + 42u);
                                                                                if (_e1303_ < 320u) {
                                                                                } else {
                                                                                    break;
                                                                                }
                                                                                let _e1306_ = buf_r[_e1303_];
                                                                                phi_2147_ = 1u;
                                                                                phi_2150_ = ((0.5f * _e1296_) + (_e1299_ * (_e1302_ + _e1306_)));
                                                                                loop {
                                                                                    let _e1311_ = phi_2147_;
                                                                                    let _e1313_ = phi_2150_;
                                                                                    local_43_ = _e1313_;
                                                                                    let _e1314_ = (_e1311_ < 6u);
                                                                                    if _e1314_ {
                                                                                        if _e1314_ {
                                                                                        } else {
                                                                                            phi_11799_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e1316_ = local_22_[_e1311_];
                                                                                        let _e1317_ = (2u * _e1311_);
                                                                                        let _e1318_ = (_e991_ - _e1317_);
                                                                                        if (_e1318_ < 320u) {
                                                                                        } else {
                                                                                            phi_11799_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e1321_ = buf_r[_e1318_];
                                                                                        let _e1323_ = (_e991_ - (22u - _e1317_));
                                                                                        if (_e1323_ < 320u) {
                                                                                        } else {
                                                                                            phi_11799_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e1326_ = buf_r[_e1323_];
                                                                                        phi_2148_ = (_e1311_ + 1u);
                                                                                        phi_2151_ = (_e1313_ + (_e1316_ * (_e1321_ + _e1326_)));
                                                                                    } else {
                                                                                        phi_2148_ = u32();
                                                                                        phi_2151_ = f32();
                                                                                    }
                                                                                    let _e1332_ = phi_2148_;
                                                                                    let _e1334_ = phi_2151_;
                                                                                    phi_2147_ = _e1332_;
                                                                                    phi_2150_ = _e1334_;
                                                                                    phi_11799_ = _e1179_;
                                                                                    if !(_e1314_) {
                                                                                        break;
                                                                                    }
                                                                                }
                                                                                let _e1337_ = phi_11799_;
                                                                                if _e1337_ {
                                                                                    break;
                                                                                }
                                                                                let _e1339_ = local_43_;
                                                                                let _e1340_ = bitcast<u32>(_e1339_);
                                                                                let _e1341_ = (_e1340_ & 2139095040u);
                                                                                if (_e1341_ == 2139095040u) {
                                                                                    phi_2198_ = true;
                                                                                } else {
                                                                                    phi_2198_ = (_e1341_ == 0u);
                                                                                }
                                                                                let _e1345_ = phi_2198_;
                                                                                phi_2227_ = bitcast<f32>(select(_e1340_, 0u, _e1345_));
                                                                            } else {
                                                                                if (_e991_ < 320u) {
                                                                                } else {
                                                                                    break;
                                                                                }
                                                                                let _e1350_ = buf_r[_e991_];
                                                                                let _e1351_ = bitcast<u32>(_e1350_);
                                                                                let _e1352_ = (_e1351_ & 2139095040u);
                                                                                if (_e1352_ == 2139095040u) {
                                                                                    phi_2221_ = true;
                                                                                } else {
                                                                                    phi_2221_ = (_e1352_ == 0u);
                                                                                }
                                                                                let _e1356_ = phi_2221_;
                                                                                phi_2227_ = bitcast<f32>(select(_e1351_, 0u, _e1356_));
                                                                            }
                                                                            let _e1360_ = phi_2227_;
                                                                            phi_2228_ = _e1360_;
                                                                        }
                                                                        let _e1362_ = phi_2228_;
                                                                        phi_2229_ = _e1362_;
                                                                    }
                                                                    let _e1364_ = phi_2229_;
                                                                    phi_2230_ = _e1364_;
                                                                }
                                                                let _e1366_ = phi_2230_;
                                                                let _e1369_ = ((_e186_ + (_e908_ * _e146_)) + _e987_);
                                                                let _e1370_ = (_e1369_ < _e134_);
                                                                if _e1370_ {
                                                                    if _e1370_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e1369_] = _e1181_;
                                                                }
                                                                if _e168_ {
                                                                } else {
                                                                    let _e1376_ = ((_e186_ + ((_e908_ + 1u) * _e146_)) + _e987_);
                                                                    let _e1377_ = (_e1376_ < _e134_);
                                                                    if _e1377_ {
                                                                        if _e1377_ {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        primary_out.member[_e1376_] = _e1366_;
                                                                    }
                                                                    let _e1380_ = (_e163_ + _e908_);
                                                                    let _e1383_ = ((_e186_ + (_e1380_ * _e146_)) + _e987_);
                                                                    let _e1384_ = (_e1383_ < _e134_);
                                                                    if _e1384_ {
                                                                        if _e1384_ {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        primary_out.member[_e1383_] = _e1181_;
                                                                    }
                                                                    let _e1390_ = ((_e186_ + ((_e1380_ + 1u) * _e146_)) + _e987_);
                                                                    let _e1391_ = (_e1390_ < _e134_);
                                                                    if _e1391_ {
                                                                        if _e1391_ {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        primary_out.member[_e1390_] = _e1366_;
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    } else {
                                                        if (_e909_ < _e146_) {
                                                            if _e931_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e1395_ = buf_l[_e930_];
                                                            if _e931_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e1396_ = buf_r[_e930_];
                                                            let _e1399_ = ((_e186_ + (_e908_ * _e146_)) + _e909_);
                                                            let _e1400_ = (_e1399_ < _e134_);
                                                            if _e1400_ {
                                                                if _e1400_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                primary_out.member[_e1399_] = _e1395_;
                                                            }
                                                            if _e168_ {
                                                            } else {
                                                                let _e1406_ = ((_e186_ + ((_e908_ + 1u) * _e146_)) + _e909_);
                                                                let _e1407_ = (_e1406_ < _e134_);
                                                                if _e1407_ {
                                                                    if _e1407_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e1406_] = _e1396_;
                                                                }
                                                                let _e1410_ = (_e163_ + _e908_);
                                                                let _e1413_ = ((_e186_ + (_e1410_ * _e146_)) + _e909_);
                                                                let _e1414_ = (_e1413_ < _e134_);
                                                                if _e1414_ {
                                                                    if _e1414_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e1413_] = _e1395_;
                                                                }
                                                                let _e1420_ = ((_e186_ + ((_e1410_ + 1u) * _e146_)) + _e909_);
                                                                let _e1421_ = (_e1420_ < _e134_);
                                                                if _e1421_ {
                                                                    if _e1421_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e1420_] = _e1396_;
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
                                if (_e159_ == 2u) {
                                    let _e1427_ = uniforms.member.member_6_;
                                    let _e1429_ = ((_e1427_ & 1u) != 0u);
                                    let _e1432_ = uniforms.member.member_5_;
                                    let _e1433_ = (_e1432_ == 3u);
                                    let _e1434_ = select(1u, 2u, _e1433_);
                                    let _e1439_ = (_e123_.x * 256u);
                                    if (_e123_.y >= _e149_) {
                                    } else {
                                        if (_e123_.z >= _e152_) {
                                        } else {
                                            if (_e1439_ >= _e143_) {
                                            } else {
                                                let _e1444_ = ((_e123_.z * _e149_) + _e123_.y);
                                                let _e1445_ = select(6u, 3u, _e1429_);
                                                if (_e1432_ != 0u) {
                                                    phi_2422_ = (_e1439_ >> bitcast<u32>(1i));
                                                } else {
                                                    phi_2422_ = _e1439_;
                                                }
                                                let _e1449_ = phi_2422_;
                                                let _e1450_ = (_e1449_ + _e140_);
                                                if (_e1450_ < _e146_) {
                                                    let _e1453_ = ((_e123_.z * _e146_) + _e1450_);
                                                    let _e1454_ = (_e1453_ < _e132_);
                                                    if _e1454_ {
                                                        if _e1454_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e1457_ = dry_or_upstream_adj.member[_e1453_];
                                                        phi_2441_ = _e1457_;
                                                    } else {
                                                        phi_2441_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e1459_ = phi_2441_;
                                                    phi_2442_ = _e1459_;
                                                } else {
                                                    phi_2442_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e1461_ = phi_2442_;
                                                let _e1463_ = bitcast<u32>(_e1461_.x);
                                                let _e1464_ = (_e1463_ & 2139095040u);
                                                if (_e1464_ == 2139095040u) {
                                                    phi_2454_ = true;
                                                } else {
                                                    phi_2454_ = (_e1464_ == 0u);
                                                }
                                                let _e1468_ = phi_2454_;
                                                let _e1471_ = (_e140_ < 320u);
                                                if _e1471_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e140_] = bitcast<f32>(select(_e1463_, 0u, _e1468_));
                                                if _e1429_ {
                                                    phi_2486_ = 0f;
                                                } else {
                                                    let _e1474_ = bitcast<u32>(_e1461_.y);
                                                    let _e1475_ = (_e1474_ & 2139095040u);
                                                    if (_e1475_ == 2139095040u) {
                                                        phi_2480_ = true;
                                                    } else {
                                                        phi_2480_ = (_e1475_ == 0u);
                                                    }
                                                    let _e1479_ = phi_2480_;
                                                    phi_2486_ = bitcast<f32>(select(_e1474_, 0u, _e1479_));
                                                }
                                                let _e1483_ = phi_2486_;
                                                if _e1471_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e140_] = _e1483_;
                                                workgroupBarrier();
                                                let _e1485_ = (_e1439_ + _e140_);
                                                let _e1486_ = (_e1485_ < _e143_);
                                                if _e1486_ {
                                                    if (_e1432_ == 0u) {
                                                        let _e1488_ = (_e1485_ - _e1449_);
                                                        let _e1489_ = (_e1488_ < 320u);
                                                        if _e1489_ {
                                                            if _e1489_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e1491_ = buf_l[_e1488_];
                                                            let _e1492_ = bitcast<u32>(_e1491_);
                                                            let _e1493_ = (_e1492_ & 2139095040u);
                                                            if (_e1493_ == 2139095040u) {
                                                                phi_2524_ = true;
                                                            } else {
                                                                phi_2524_ = (_e1493_ == 0u);
                                                            }
                                                            let _e1497_ = phi_2524_;
                                                            phi_2530_ = bitcast<f32>(select(_e1492_, 0u, _e1497_));
                                                        } else {
                                                            phi_2530_ = 0f;
                                                        }
                                                        let _e1501_ = phi_2530_;
                                                        phi_11207_ = false;
                                                        phi_2815_ = _e1501_;
                                                    } else {
                                                        let _e1503_ = ((_e1485_ & 1u) != 0u);
                                                        if (_e1432_ == 1u) {
                                                            if _e1503_ {
                                                                let _e1508_ = (((_e1485_ + 15u) >> bitcast<u32>(1i)) - _e1449_);
                                                                if (_e1508_ < 320u) {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e1511_ = buf_l[_e1508_];
                                                                let _e1513_ = bitcast<u32>((0.5f * _e1511_));
                                                                let _e1514_ = (_e1513_ & 2139095040u);
                                                                if (_e1514_ == 2139095040u) {
                                                                    phi_2561_ = true;
                                                                } else {
                                                                    phi_2561_ = (_e1514_ == 0u);
                                                                }
                                                                let _e1518_ = phi_2561_;
                                                                phi_11212_ = false;
                                                                phi_2625_ = bitcast<f32>(select(_e1513_, 0u, _e1518_));
                                                            } else {
                                                                local_15_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                let _e1523_ = ((_e1485_ >> bitcast<u32>(1i)) - _e1449_);
                                                                phi_2570_ = 0u;
                                                                phi_2573_ = 0f;
                                                                loop {
                                                                    let _e1525_ = phi_2570_;
                                                                    let _e1527_ = phi_2573_;
                                                                    local_44_ = _e1527_;
                                                                    let _e1528_ = (_e1525_ < 8u);
                                                                    if _e1528_ {
                                                                        if _e1528_ {
                                                                        } else {
                                                                            phi_11200_ = true;
                                                                            break;
                                                                        }
                                                                        let _e1530_ = local_15_[_e1525_];
                                                                        let _e1531_ = (_e1523_ + _e1525_);
                                                                        if (_e1531_ < 320u) {
                                                                        } else {
                                                                            phi_11200_ = true;
                                                                            break;
                                                                        }
                                                                        let _e1534_ = buf_l[_e1531_];
                                                                        let _e1536_ = ((_e1523_ + 15u) - _e1525_);
                                                                        if (_e1536_ < 320u) {
                                                                        } else {
                                                                            phi_11200_ = true;
                                                                            break;
                                                                        }
                                                                        let _e1539_ = buf_l[_e1536_];
                                                                        phi_2571_ = (_e1525_ + 1u);
                                                                        phi_2574_ = (_e1527_ + (_e1530_ * (_e1534_ + _e1539_)));
                                                                    } else {
                                                                        phi_2571_ = u32();
                                                                        phi_2574_ = f32();
                                                                    }
                                                                    let _e1545_ = phi_2571_;
                                                                    let _e1547_ = phi_2574_;
                                                                    phi_2570_ = _e1545_;
                                                                    phi_2573_ = _e1547_;
                                                                    phi_11200_ = false;
                                                                    if !(_e1528_) {
                                                                        break;
                                                                    }
                                                                }
                                                                let _e1550_ = phi_11200_;
                                                                if _e1550_ {
                                                                    break;
                                                                }
                                                                let _e1552_ = local_44_;
                                                                let _e1553_ = bitcast<u32>(_e1552_);
                                                                let _e1554_ = (_e1553_ & 2139095040u);
                                                                if (_e1554_ == 2139095040u) {
                                                                    phi_2619_ = true;
                                                                } else {
                                                                    phi_2619_ = (_e1554_ == 0u);
                                                                }
                                                                let _e1558_ = phi_2619_;
                                                                phi_11212_ = _e1550_;
                                                                phi_2625_ = bitcast<f32>(select(_e1553_, 0u, _e1558_));
                                                            }
                                                            let _e1562_ = phi_11212_;
                                                            let _e1564_ = phi_2625_;
                                                            phi_11211_ = _e1562_;
                                                            phi_2814_ = _e1564_;
                                                        } else {
                                                            if (_e1432_ == 2u) {
                                                                if _e1503_ {
                                                                    let _e1569_ = (((_e1485_ + 31u) >> bitcast<u32>(1i)) - _e1449_);
                                                                    if (_e1569_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e1572_ = buf_l[_e1569_];
                                                                    let _e1574_ = bitcast<u32>((0.5f * _e1572_));
                                                                    let _e1575_ = (_e1574_ & 2139095040u);
                                                                    if (_e1575_ == 2139095040u) {
                                                                        phi_2654_ = true;
                                                                    } else {
                                                                        phi_2654_ = (_e1575_ == 0u);
                                                                    }
                                                                    let _e1579_ = phi_2654_;
                                                                    phi_11218_ = false;
                                                                    phi_2718_ = bitcast<f32>(select(_e1574_, 0u, _e1579_));
                                                                } else {
                                                                    local_16_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                    let _e1584_ = ((_e1485_ >> bitcast<u32>(1i)) - _e1449_);
                                                                    phi_2663_ = 0u;
                                                                    phi_2666_ = 0f;
                                                                    loop {
                                                                        let _e1586_ = phi_2663_;
                                                                        let _e1588_ = phi_2666_;
                                                                        local_45_ = _e1588_;
                                                                        let _e1589_ = (_e1586_ < 16u);
                                                                        if _e1589_ {
                                                                            if _e1589_ {
                                                                            } else {
                                                                                phi_11197_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1591_ = local_16_[_e1586_];
                                                                            let _e1592_ = (_e1584_ + _e1586_);
                                                                            if (_e1592_ < 320u) {
                                                                            } else {
                                                                                phi_11197_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1595_ = buf_l[_e1592_];
                                                                            let _e1597_ = ((_e1584_ + 31u) - _e1586_);
                                                                            if (_e1597_ < 320u) {
                                                                            } else {
                                                                                phi_11197_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1600_ = buf_l[_e1597_];
                                                                            phi_2664_ = (_e1586_ + 1u);
                                                                            phi_2667_ = (_e1588_ + (_e1591_ * (_e1595_ + _e1600_)));
                                                                        } else {
                                                                            phi_2664_ = u32();
                                                                            phi_2667_ = f32();
                                                                        }
                                                                        let _e1606_ = phi_2664_;
                                                                        let _e1608_ = phi_2667_;
                                                                        phi_2663_ = _e1606_;
                                                                        phi_2666_ = _e1608_;
                                                                        phi_11197_ = false;
                                                                        if !(_e1589_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e1611_ = phi_11197_;
                                                                    if _e1611_ {
                                                                        break;
                                                                    }
                                                                    let _e1613_ = local_45_;
                                                                    let _e1614_ = bitcast<u32>(_e1613_);
                                                                    let _e1615_ = (_e1614_ & 2139095040u);
                                                                    if (_e1615_ == 2139095040u) {
                                                                        phi_2712_ = true;
                                                                    } else {
                                                                        phi_2712_ = (_e1615_ == 0u);
                                                                    }
                                                                    let _e1619_ = phi_2712_;
                                                                    phi_11218_ = _e1611_;
                                                                    phi_2718_ = bitcast<f32>(select(_e1614_, 0u, _e1619_));
                                                                }
                                                                let _e1623_ = phi_11218_;
                                                                let _e1625_ = phi_2718_;
                                                                phi_11217_ = _e1623_;
                                                                phi_2813_ = _e1625_;
                                                            } else {
                                                                if _e1433_ {
                                                                    if _e1503_ {
                                                                        let _e1629_ = (((_e1485_ + 11u) >> bitcast<u32>(1i)) - _e1449_);
                                                                        if (_e1629_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1632_ = buf_l[_e1629_];
                                                                        let _e1634_ = bitcast<u32>((0.5f * _e1632_));
                                                                        let _e1635_ = (_e1634_ & 2139095040u);
                                                                        if (_e1635_ == 2139095040u) {
                                                                            phi_2747_ = true;
                                                                        } else {
                                                                            phi_2747_ = (_e1635_ == 0u);
                                                                        }
                                                                        let _e1639_ = phi_2747_;
                                                                        phi_11224_ = false;
                                                                        phi_2811_ = bitcast<f32>(select(_e1634_, 0u, _e1639_));
                                                                    } else {
                                                                        local_17_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                        let _e1644_ = ((_e1485_ >> bitcast<u32>(1i)) - _e1449_);
                                                                        phi_2756_ = 0u;
                                                                        phi_2759_ = 0f;
                                                                        loop {
                                                                            let _e1646_ = phi_2756_;
                                                                            let _e1648_ = phi_2759_;
                                                                            local_46_ = _e1648_;
                                                                            let _e1649_ = (_e1646_ < 6u);
                                                                            if _e1649_ {
                                                                                if _e1649_ {
                                                                                } else {
                                                                                    phi_11184_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1651_ = local_17_[_e1646_];
                                                                                let _e1652_ = (_e1644_ + _e1646_);
                                                                                if (_e1652_ < 320u) {
                                                                                } else {
                                                                                    phi_11184_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1655_ = buf_l[_e1652_];
                                                                                let _e1657_ = ((_e1644_ + 11u) - _e1646_);
                                                                                if (_e1657_ < 320u) {
                                                                                } else {
                                                                                    phi_11184_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1660_ = buf_l[_e1657_];
                                                                                phi_2757_ = (_e1646_ + 1u);
                                                                                phi_2760_ = (_e1648_ + (_e1651_ * (_e1655_ + _e1660_)));
                                                                            } else {
                                                                                phi_2757_ = u32();
                                                                                phi_2760_ = f32();
                                                                            }
                                                                            let _e1666_ = phi_2757_;
                                                                            let _e1668_ = phi_2760_;
                                                                            phi_2756_ = _e1666_;
                                                                            phi_2759_ = _e1668_;
                                                                            phi_11184_ = false;
                                                                            if !(_e1649_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e1671_ = phi_11184_;
                                                                        if _e1671_ {
                                                                            break;
                                                                        }
                                                                        let _e1673_ = local_46_;
                                                                        let _e1674_ = bitcast<u32>(_e1673_);
                                                                        let _e1675_ = (_e1674_ & 2139095040u);
                                                                        if (_e1675_ == 2139095040u) {
                                                                            phi_2805_ = true;
                                                                        } else {
                                                                            phi_2805_ = (_e1675_ == 0u);
                                                                        }
                                                                        let _e1679_ = phi_2805_;
                                                                        phi_11224_ = _e1671_;
                                                                        phi_2811_ = bitcast<f32>(select(_e1674_, 0u, _e1679_));
                                                                    }
                                                                    let _e1683_ = phi_11224_;
                                                                    let _e1685_ = phi_2811_;
                                                                    phi_11223_ = _e1683_;
                                                                    phi_2812_ = _e1685_;
                                                                } else {
                                                                    phi_11223_ = false;
                                                                    phi_2812_ = 0f;
                                                                }
                                                                let _e1687_ = phi_11223_;
                                                                let _e1689_ = phi_2812_;
                                                                phi_11217_ = _e1687_;
                                                                phi_2813_ = _e1689_;
                                                            }
                                                            let _e1691_ = phi_11217_;
                                                            let _e1693_ = phi_2813_;
                                                            phi_11211_ = _e1691_;
                                                            phi_2814_ = _e1693_;
                                                        }
                                                        let _e1695_ = phi_11211_;
                                                        let _e1697_ = phi_2814_;
                                                        phi_11207_ = _e1695_;
                                                        phi_2815_ = _e1697_;
                                                    }
                                                    let _e1699_ = phi_11207_;
                                                    let _e1701_ = phi_2815_;
                                                    phi_11206_ = _e1699_;
                                                    phi_2816_ = _e1701_;
                                                } else {
                                                    phi_11206_ = false;
                                                    phi_2816_ = 0f;
                                                }
                                                let _e1703_ = phi_11206_;
                                                let _e1705_ = phi_2816_;
                                                if _e1486_ {
                                                    if _e1429_ {
                                                        phi_11240_ = _e1703_;
                                                        phi_3141_ = f32();
                                                    } else {
                                                        if (_e1432_ == 0u) {
                                                            let _e1707_ = (_e1485_ - _e1449_);
                                                            let _e1708_ = (_e1707_ < 320u);
                                                            if _e1708_ {
                                                                if _e1708_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e1710_ = buf_r[_e1707_];
                                                                let _e1711_ = bitcast<u32>(_e1710_);
                                                                let _e1712_ = (_e1711_ & 2139095040u);
                                                                if (_e1712_ == 2139095040u) {
                                                                    phi_2849_ = true;
                                                                } else {
                                                                    phi_2849_ = (_e1712_ == 0u);
                                                                }
                                                                let _e1716_ = phi_2849_;
                                                                phi_2855_ = bitcast<f32>(select(_e1711_, 0u, _e1716_));
                                                            } else {
                                                                phi_2855_ = 0f;
                                                            }
                                                            let _e1720_ = phi_2855_;
                                                            phi_11241_ = _e1703_;
                                                            phi_3140_ = _e1720_;
                                                        } else {
                                                            let _e1722_ = ((_e1485_ & 1u) != 0u);
                                                            if (_e1432_ == 1u) {
                                                                if _e1722_ {
                                                                    let _e1727_ = (((_e1485_ + 15u) >> bitcast<u32>(1i)) - _e1449_);
                                                                    if (_e1727_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e1730_ = buf_r[_e1727_];
                                                                    let _e1732_ = bitcast<u32>((0.5f * _e1730_));
                                                                    let _e1733_ = (_e1732_ & 2139095040u);
                                                                    if (_e1733_ == 2139095040u) {
                                                                        phi_2886_ = true;
                                                                    } else {
                                                                        phi_2886_ = (_e1733_ == 0u);
                                                                    }
                                                                    let _e1737_ = phi_2886_;
                                                                    phi_11246_ = _e1703_;
                                                                    phi_2950_ = bitcast<f32>(select(_e1732_, 0u, _e1737_));
                                                                } else {
                                                                    local_12_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                    let _e1742_ = ((_e1485_ >> bitcast<u32>(1i)) - _e1449_);
                                                                    phi_2895_ = 0u;
                                                                    phi_2898_ = 0f;
                                                                    loop {
                                                                        let _e1744_ = phi_2895_;
                                                                        let _e1746_ = phi_2898_;
                                                                        local_47_ = _e1746_;
                                                                        let _e1747_ = (_e1744_ < 8u);
                                                                        if _e1747_ {
                                                                            if _e1747_ {
                                                                            } else {
                                                                                phi_11232_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1749_ = local_12_[_e1744_];
                                                                            let _e1750_ = (_e1742_ + _e1744_);
                                                                            if (_e1750_ < 320u) {
                                                                            } else {
                                                                                phi_11232_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1753_ = buf_r[_e1750_];
                                                                            let _e1755_ = ((_e1742_ + 15u) - _e1744_);
                                                                            if (_e1755_ < 320u) {
                                                                            } else {
                                                                                phi_11232_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1758_ = buf_r[_e1755_];
                                                                            phi_2896_ = (_e1744_ + 1u);
                                                                            phi_2899_ = (_e1746_ + (_e1749_ * (_e1753_ + _e1758_)));
                                                                        } else {
                                                                            phi_2896_ = u32();
                                                                            phi_2899_ = f32();
                                                                        }
                                                                        let _e1764_ = phi_2896_;
                                                                        let _e1766_ = phi_2899_;
                                                                        phi_2895_ = _e1764_;
                                                                        phi_2898_ = _e1766_;
                                                                        phi_11232_ = _e1703_;
                                                                        if !(_e1747_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e1769_ = phi_11232_;
                                                                    if _e1769_ {
                                                                        break;
                                                                    }
                                                                    let _e1771_ = local_47_;
                                                                    let _e1772_ = bitcast<u32>(_e1771_);
                                                                    let _e1773_ = (_e1772_ & 2139095040u);
                                                                    if (_e1773_ == 2139095040u) {
                                                                        phi_2944_ = true;
                                                                    } else {
                                                                        phi_2944_ = (_e1773_ == 0u);
                                                                    }
                                                                    let _e1777_ = phi_2944_;
                                                                    phi_11246_ = _e1769_;
                                                                    phi_2950_ = bitcast<f32>(select(_e1772_, 0u, _e1777_));
                                                                }
                                                                let _e1781_ = phi_11246_;
                                                                let _e1783_ = phi_2950_;
                                                                phi_11245_ = _e1781_;
                                                                phi_3139_ = _e1783_;
                                                            } else {
                                                                if (_e1432_ == 2u) {
                                                                    if _e1722_ {
                                                                        let _e1788_ = (((_e1485_ + 31u) >> bitcast<u32>(1i)) - _e1449_);
                                                                        if (_e1788_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1791_ = buf_r[_e1788_];
                                                                        let _e1793_ = bitcast<u32>((0.5f * _e1791_));
                                                                        let _e1794_ = (_e1793_ & 2139095040u);
                                                                        if (_e1794_ == 2139095040u) {
                                                                            phi_2979_ = true;
                                                                        } else {
                                                                            phi_2979_ = (_e1794_ == 0u);
                                                                        }
                                                                        let _e1798_ = phi_2979_;
                                                                        phi_11252_ = _e1703_;
                                                                        phi_3043_ = bitcast<f32>(select(_e1793_, 0u, _e1798_));
                                                                    } else {
                                                                        local_13_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                        let _e1803_ = ((_e1485_ >> bitcast<u32>(1i)) - _e1449_);
                                                                        phi_2988_ = 0u;
                                                                        phi_2991_ = 0f;
                                                                        loop {
                                                                            let _e1805_ = phi_2988_;
                                                                            let _e1807_ = phi_2991_;
                                                                            local_48_ = _e1807_;
                                                                            let _e1808_ = (_e1805_ < 16u);
                                                                            if _e1808_ {
                                                                                if _e1808_ {
                                                                                } else {
                                                                                    phi_11229_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1810_ = local_13_[_e1805_];
                                                                                let _e1811_ = (_e1803_ + _e1805_);
                                                                                if (_e1811_ < 320u) {
                                                                                } else {
                                                                                    phi_11229_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1814_ = buf_r[_e1811_];
                                                                                let _e1816_ = ((_e1803_ + 31u) - _e1805_);
                                                                                if (_e1816_ < 320u) {
                                                                                } else {
                                                                                    phi_11229_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1819_ = buf_r[_e1816_];
                                                                                phi_2989_ = (_e1805_ + 1u);
                                                                                phi_2992_ = (_e1807_ + (_e1810_ * (_e1814_ + _e1819_)));
                                                                            } else {
                                                                                phi_2989_ = u32();
                                                                                phi_2992_ = f32();
                                                                            }
                                                                            let _e1825_ = phi_2989_;
                                                                            let _e1827_ = phi_2992_;
                                                                            phi_2988_ = _e1825_;
                                                                            phi_2991_ = _e1827_;
                                                                            phi_11229_ = _e1703_;
                                                                            if !(_e1808_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e1830_ = phi_11229_;
                                                                        if _e1830_ {
                                                                            break;
                                                                        }
                                                                        let _e1832_ = local_48_;
                                                                        let _e1833_ = bitcast<u32>(_e1832_);
                                                                        let _e1834_ = (_e1833_ & 2139095040u);
                                                                        if (_e1834_ == 2139095040u) {
                                                                            phi_3037_ = true;
                                                                        } else {
                                                                            phi_3037_ = (_e1834_ == 0u);
                                                                        }
                                                                        let _e1838_ = phi_3037_;
                                                                        phi_11252_ = _e1830_;
                                                                        phi_3043_ = bitcast<f32>(select(_e1833_, 0u, _e1838_));
                                                                    }
                                                                    let _e1842_ = phi_11252_;
                                                                    let _e1844_ = phi_3043_;
                                                                    phi_11251_ = _e1842_;
                                                                    phi_3138_ = _e1844_;
                                                                } else {
                                                                    if _e1433_ {
                                                                        if _e1722_ {
                                                                            let _e1848_ = (((_e1485_ + 11u) >> bitcast<u32>(1i)) - _e1449_);
                                                                            if (_e1848_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e1851_ = buf_r[_e1848_];
                                                                            let _e1853_ = bitcast<u32>((0.5f * _e1851_));
                                                                            let _e1854_ = (_e1853_ & 2139095040u);
                                                                            if (_e1854_ == 2139095040u) {
                                                                                phi_3072_ = true;
                                                                            } else {
                                                                                phi_3072_ = (_e1854_ == 0u);
                                                                            }
                                                                            let _e1858_ = phi_3072_;
                                                                            phi_11258_ = _e1703_;
                                                                            phi_3136_ = bitcast<f32>(select(_e1853_, 0u, _e1858_));
                                                                        } else {
                                                                            local_14_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                            let _e1863_ = ((_e1485_ >> bitcast<u32>(1i)) - _e1449_);
                                                                            phi_3081_ = 0u;
                                                                            phi_3084_ = 0f;
                                                                            loop {
                                                                                let _e1865_ = phi_3081_;
                                                                                let _e1867_ = phi_3084_;
                                                                                local_49_ = _e1867_;
                                                                                let _e1868_ = (_e1865_ < 6u);
                                                                                if _e1868_ {
                                                                                    if _e1868_ {
                                                                                    } else {
                                                                                        phi_11203_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1870_ = local_14_[_e1865_];
                                                                                    let _e1871_ = (_e1863_ + _e1865_);
                                                                                    if (_e1871_ < 320u) {
                                                                                    } else {
                                                                                        phi_11203_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1874_ = buf_r[_e1871_];
                                                                                    let _e1876_ = ((_e1863_ + 11u) - _e1865_);
                                                                                    if (_e1876_ < 320u) {
                                                                                    } else {
                                                                                        phi_11203_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1879_ = buf_r[_e1876_];
                                                                                    phi_3082_ = (_e1865_ + 1u);
                                                                                    phi_3085_ = (_e1867_ + (_e1870_ * (_e1874_ + _e1879_)));
                                                                                } else {
                                                                                    phi_3082_ = u32();
                                                                                    phi_3085_ = f32();
                                                                                }
                                                                                let _e1885_ = phi_3082_;
                                                                                let _e1887_ = phi_3085_;
                                                                                phi_3081_ = _e1885_;
                                                                                phi_3084_ = _e1887_;
                                                                                phi_11203_ = _e1703_;
                                                                                if !(_e1868_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e1890_ = phi_11203_;
                                                                            if _e1890_ {
                                                                                break;
                                                                            }
                                                                            let _e1892_ = local_49_;
                                                                            let _e1893_ = bitcast<u32>(_e1892_);
                                                                            let _e1894_ = (_e1893_ & 2139095040u);
                                                                            if (_e1894_ == 2139095040u) {
                                                                                phi_3130_ = true;
                                                                            } else {
                                                                                phi_3130_ = (_e1894_ == 0u);
                                                                            }
                                                                            let _e1898_ = phi_3130_;
                                                                            phi_11258_ = _e1890_;
                                                                            phi_3136_ = bitcast<f32>(select(_e1893_, 0u, _e1898_));
                                                                        }
                                                                        let _e1902_ = phi_11258_;
                                                                        let _e1904_ = phi_3136_;
                                                                        phi_11257_ = _e1902_;
                                                                        phi_3137_ = _e1904_;
                                                                    } else {
                                                                        phi_11257_ = _e1703_;
                                                                        phi_3137_ = 0f;
                                                                    }
                                                                    let _e1906_ = phi_11257_;
                                                                    let _e1908_ = phi_3137_;
                                                                    phi_11251_ = _e1906_;
                                                                    phi_3138_ = _e1908_;
                                                                }
                                                                let _e1910_ = phi_11251_;
                                                                let _e1912_ = phi_3138_;
                                                                phi_11245_ = _e1910_;
                                                                phi_3139_ = _e1912_;
                                                            }
                                                            let _e1914_ = phi_11245_;
                                                            let _e1916_ = phi_3139_;
                                                            phi_11241_ = _e1914_;
                                                            phi_3140_ = _e1916_;
                                                        }
                                                        let _e1918_ = phi_11241_;
                                                        let _e1920_ = phi_3140_;
                                                        phi_11240_ = _e1918_;
                                                        phi_3141_ = _e1920_;
                                                    }
                                                    let _e1922_ = phi_11240_;
                                                    let _e1924_ = phi_3141_;
                                                    phi_11239_ = _e1922_;
                                                    phi_3142_ = _e1924_;
                                                } else {
                                                    phi_11239_ = _e1703_;
                                                    phi_3142_ = f32();
                                                }
                                                let _e1926_ = phi_11239_;
                                                let _e1928_ = phi_3142_;
                                                let _e1930_ = select(_e1928_, 0f, select(true, _e1429_, _e1486_));
                                                if _e1486_ {
                                                    let _e1931_ = (_e1485_ + _e1434_);
                                                    let _e1932_ = (_e1931_ < _e143_);
                                                    if _e1932_ {
                                                        if (_e1432_ == 0u) {
                                                            let _e1934_ = (_e1931_ - _e1449_);
                                                            let _e1935_ = (_e1934_ < 320u);
                                                            if _e1935_ {
                                                                if _e1935_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e1937_ = buf_l[_e1934_];
                                                                let _e1938_ = bitcast<u32>(_e1937_);
                                                                let _e1939_ = (_e1938_ & 2139095040u);
                                                                if (_e1939_ == 2139095040u) {
                                                                    phi_3183_ = true;
                                                                } else {
                                                                    phi_3183_ = (_e1939_ == 0u);
                                                                }
                                                                let _e1943_ = phi_3183_;
                                                                phi_3189_ = bitcast<f32>(select(_e1938_, 0u, _e1943_));
                                                            } else {
                                                                phi_3189_ = 0f;
                                                            }
                                                            let _e1947_ = phi_3189_;
                                                            phi_11275_ = _e1926_;
                                                            phi_3474_ = _e1947_;
                                                        } else {
                                                            let _e1949_ = ((_e1931_ & 1u) != 0u);
                                                            if (_e1432_ == 1u) {
                                                                if _e1949_ {
                                                                    let _e1954_ = (((_e1931_ + 15u) >> bitcast<u32>(1i)) - _e1449_);
                                                                    if (_e1954_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e1957_ = buf_l[_e1954_];
                                                                    let _e1959_ = bitcast<u32>((0.5f * _e1957_));
                                                                    let _e1960_ = (_e1959_ & 2139095040u);
                                                                    if (_e1960_ == 2139095040u) {
                                                                        phi_3220_ = true;
                                                                    } else {
                                                                        phi_3220_ = (_e1960_ == 0u);
                                                                    }
                                                                    let _e1964_ = phi_3220_;
                                                                    phi_11280_ = _e1926_;
                                                                    phi_3284_ = bitcast<f32>(select(_e1959_, 0u, _e1964_));
                                                                } else {
                                                                    local_9_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                    let _e1969_ = ((_e1931_ >> bitcast<u32>(1i)) - _e1449_);
                                                                    phi_3229_ = 0u;
                                                                    phi_3232_ = 0f;
                                                                    loop {
                                                                        let _e1971_ = phi_3229_;
                                                                        let _e1973_ = phi_3232_;
                                                                        local_50_ = _e1973_;
                                                                        let _e1974_ = (_e1971_ < 8u);
                                                                        if _e1974_ {
                                                                            if _e1974_ {
                                                                            } else {
                                                                                phi_11266_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1976_ = local_9_[_e1971_];
                                                                            let _e1977_ = (_e1969_ + _e1971_);
                                                                            if (_e1977_ < 320u) {
                                                                            } else {
                                                                                phi_11266_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1980_ = buf_l[_e1977_];
                                                                            let _e1982_ = ((_e1969_ + 15u) - _e1971_);
                                                                            if (_e1982_ < 320u) {
                                                                            } else {
                                                                                phi_11266_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1985_ = buf_l[_e1982_];
                                                                            phi_3230_ = (_e1971_ + 1u);
                                                                            phi_3233_ = (_e1973_ + (_e1976_ * (_e1980_ + _e1985_)));
                                                                        } else {
                                                                            phi_3230_ = u32();
                                                                            phi_3233_ = f32();
                                                                        }
                                                                        let _e1991_ = phi_3230_;
                                                                        let _e1993_ = phi_3233_;
                                                                        phi_3229_ = _e1991_;
                                                                        phi_3232_ = _e1993_;
                                                                        phi_11266_ = _e1926_;
                                                                        if !(_e1974_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e1996_ = phi_11266_;
                                                                    if _e1996_ {
                                                                        break;
                                                                    }
                                                                    let _e1998_ = local_50_;
                                                                    let _e1999_ = bitcast<u32>(_e1998_);
                                                                    let _e2000_ = (_e1999_ & 2139095040u);
                                                                    if (_e2000_ == 2139095040u) {
                                                                        phi_3278_ = true;
                                                                    } else {
                                                                        phi_3278_ = (_e2000_ == 0u);
                                                                    }
                                                                    let _e2004_ = phi_3278_;
                                                                    phi_11280_ = _e1996_;
                                                                    phi_3284_ = bitcast<f32>(select(_e1999_, 0u, _e2004_));
                                                                }
                                                                let _e2008_ = phi_11280_;
                                                                let _e2010_ = phi_3284_;
                                                                phi_11279_ = _e2008_;
                                                                phi_3473_ = _e2010_;
                                                            } else {
                                                                if (_e1432_ == 2u) {
                                                                    if _e1949_ {
                                                                        let _e2015_ = (((_e1931_ + 31u) >> bitcast<u32>(1i)) - _e1449_);
                                                                        if (_e2015_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e2018_ = buf_l[_e2015_];
                                                                        let _e2020_ = bitcast<u32>((0.5f * _e2018_));
                                                                        let _e2021_ = (_e2020_ & 2139095040u);
                                                                        if (_e2021_ == 2139095040u) {
                                                                            phi_3313_ = true;
                                                                        } else {
                                                                            phi_3313_ = (_e2021_ == 0u);
                                                                        }
                                                                        let _e2025_ = phi_3313_;
                                                                        phi_11286_ = _e1926_;
                                                                        phi_3377_ = bitcast<f32>(select(_e2020_, 0u, _e2025_));
                                                                    } else {
                                                                        local_10_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                        let _e2030_ = ((_e1931_ >> bitcast<u32>(1i)) - _e1449_);
                                                                        phi_3322_ = 0u;
                                                                        phi_3325_ = 0f;
                                                                        loop {
                                                                            let _e2032_ = phi_3322_;
                                                                            let _e2034_ = phi_3325_;
                                                                            local_51_ = _e2034_;
                                                                            let _e2035_ = (_e2032_ < 16u);
                                                                            if _e2035_ {
                                                                                if _e2035_ {
                                                                                } else {
                                                                                    phi_11263_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2037_ = local_10_[_e2032_];
                                                                                let _e2038_ = (_e2030_ + _e2032_);
                                                                                if (_e2038_ < 320u) {
                                                                                } else {
                                                                                    phi_11263_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2041_ = buf_l[_e2038_];
                                                                                let _e2043_ = ((_e2030_ + 31u) - _e2032_);
                                                                                if (_e2043_ < 320u) {
                                                                                } else {
                                                                                    phi_11263_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2046_ = buf_l[_e2043_];
                                                                                phi_3323_ = (_e2032_ + 1u);
                                                                                phi_3326_ = (_e2034_ + (_e2037_ * (_e2041_ + _e2046_)));
                                                                            } else {
                                                                                phi_3323_ = u32();
                                                                                phi_3326_ = f32();
                                                                            }
                                                                            let _e2052_ = phi_3323_;
                                                                            let _e2054_ = phi_3326_;
                                                                            phi_3322_ = _e2052_;
                                                                            phi_3325_ = _e2054_;
                                                                            phi_11263_ = _e1926_;
                                                                            if !(_e2035_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e2057_ = phi_11263_;
                                                                        if _e2057_ {
                                                                            break;
                                                                        }
                                                                        let _e2059_ = local_51_;
                                                                        let _e2060_ = bitcast<u32>(_e2059_);
                                                                        let _e2061_ = (_e2060_ & 2139095040u);
                                                                        if (_e2061_ == 2139095040u) {
                                                                            phi_3371_ = true;
                                                                        } else {
                                                                            phi_3371_ = (_e2061_ == 0u);
                                                                        }
                                                                        let _e2065_ = phi_3371_;
                                                                        phi_11286_ = _e2057_;
                                                                        phi_3377_ = bitcast<f32>(select(_e2060_, 0u, _e2065_));
                                                                    }
                                                                    let _e2069_ = phi_11286_;
                                                                    let _e2071_ = phi_3377_;
                                                                    phi_11285_ = _e2069_;
                                                                    phi_3472_ = _e2071_;
                                                                } else {
                                                                    if _e1433_ {
                                                                        if _e1949_ {
                                                                            let _e2075_ = (((_e1931_ + 11u) >> bitcast<u32>(1i)) - _e1449_);
                                                                            if (_e2075_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e2078_ = buf_l[_e2075_];
                                                                            let _e2080_ = bitcast<u32>((0.5f * _e2078_));
                                                                            let _e2081_ = (_e2080_ & 2139095040u);
                                                                            if (_e2081_ == 2139095040u) {
                                                                                phi_3406_ = true;
                                                                            } else {
                                                                                phi_3406_ = (_e2081_ == 0u);
                                                                            }
                                                                            let _e2085_ = phi_3406_;
                                                                            phi_11292_ = _e1926_;
                                                                            phi_3470_ = bitcast<f32>(select(_e2080_, 0u, _e2085_));
                                                                        } else {
                                                                            local_11_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                            let _e2090_ = ((_e1931_ >> bitcast<u32>(1i)) - _e1449_);
                                                                            phi_3415_ = 0u;
                                                                            phi_3418_ = 0f;
                                                                            loop {
                                                                                let _e2092_ = phi_3415_;
                                                                                let _e2094_ = phi_3418_;
                                                                                local_52_ = _e2094_;
                                                                                let _e2095_ = (_e2092_ < 6u);
                                                                                if _e2095_ {
                                                                                    if _e2095_ {
                                                                                    } else {
                                                                                        phi_11235_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e2097_ = local_11_[_e2092_];
                                                                                    let _e2098_ = (_e2090_ + _e2092_);
                                                                                    if (_e2098_ < 320u) {
                                                                                    } else {
                                                                                        phi_11235_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e2101_ = buf_l[_e2098_];
                                                                                    let _e2103_ = ((_e2090_ + 11u) - _e2092_);
                                                                                    if (_e2103_ < 320u) {
                                                                                    } else {
                                                                                        phi_11235_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e2106_ = buf_l[_e2103_];
                                                                                    phi_3416_ = (_e2092_ + 1u);
                                                                                    phi_3419_ = (_e2094_ + (_e2097_ * (_e2101_ + _e2106_)));
                                                                                } else {
                                                                                    phi_3416_ = u32();
                                                                                    phi_3419_ = f32();
                                                                                }
                                                                                let _e2112_ = phi_3416_;
                                                                                let _e2114_ = phi_3419_;
                                                                                phi_3415_ = _e2112_;
                                                                                phi_3418_ = _e2114_;
                                                                                phi_11235_ = _e1926_;
                                                                                if !(_e2095_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e2117_ = phi_11235_;
                                                                            if _e2117_ {
                                                                                break;
                                                                            }
                                                                            let _e2119_ = local_52_;
                                                                            let _e2120_ = bitcast<u32>(_e2119_);
                                                                            let _e2121_ = (_e2120_ & 2139095040u);
                                                                            if (_e2121_ == 2139095040u) {
                                                                                phi_3464_ = true;
                                                                            } else {
                                                                                phi_3464_ = (_e2121_ == 0u);
                                                                            }
                                                                            let _e2125_ = phi_3464_;
                                                                            phi_11292_ = _e2117_;
                                                                            phi_3470_ = bitcast<f32>(select(_e2120_, 0u, _e2125_));
                                                                        }
                                                                        let _e2129_ = phi_11292_;
                                                                        let _e2131_ = phi_3470_;
                                                                        phi_11291_ = _e2129_;
                                                                        phi_3471_ = _e2131_;
                                                                    } else {
                                                                        phi_11291_ = _e1926_;
                                                                        phi_3471_ = 0f;
                                                                    }
                                                                    let _e2133_ = phi_11291_;
                                                                    let _e2135_ = phi_3471_;
                                                                    phi_11285_ = _e2133_;
                                                                    phi_3472_ = _e2135_;
                                                                }
                                                                let _e2137_ = phi_11285_;
                                                                let _e2139_ = phi_3472_;
                                                                phi_11279_ = _e2137_;
                                                                phi_3473_ = _e2139_;
                                                            }
                                                            let _e2141_ = phi_11279_;
                                                            let _e2143_ = phi_3473_;
                                                            phi_11275_ = _e2141_;
                                                            phi_3474_ = _e2143_;
                                                        }
                                                        let _e2145_ = phi_11275_;
                                                        let _e2147_ = phi_3474_;
                                                        phi_11274_ = _e2145_;
                                                        phi_3475_ = _e2147_;
                                                    } else {
                                                        phi_11274_ = _e1926_;
                                                        phi_3475_ = f32();
                                                    }
                                                    let _e2149_ = phi_11274_;
                                                    let _e2151_ = phi_3475_;
                                                    phi_11273_ = _e2149_;
                                                    phi_3477_ = _e2151_;
                                                    phi_3478_ = select(true, false, _e1932_);
                                                } else {
                                                    phi_11273_ = _e1926_;
                                                    phi_3477_ = f32();
                                                    phi_3478_ = true;
                                                }
                                                let _e2154_ = phi_11273_;
                                                let _e2156_ = phi_3477_;
                                                let _e2158_ = phi_3478_;
                                                if _e1486_ {
                                                    if _e1429_ {
                                                        phi_11372_ = _e2154_;
                                                        phi_3815_ = f32();
                                                        phi_3816_ = true;
                                                    } else {
                                                        let _e2160_ = (_e1485_ + _e1434_);
                                                        let _e2161_ = (_e2160_ < _e143_);
                                                        if _e2161_ {
                                                            if (_e1432_ == 0u) {
                                                                let _e2163_ = (_e2160_ - _e1449_);
                                                                let _e2164_ = (_e2163_ < 320u);
                                                                if _e2164_ {
                                                                    if _e2164_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e2166_ = buf_r[_e2163_];
                                                                    let _e2167_ = bitcast<u32>(_e2166_);
                                                                    let _e2168_ = (_e2167_ & 2139095040u);
                                                                    if (_e2168_ == 2139095040u) {
                                                                        phi_3521_ = true;
                                                                    } else {
                                                                        phi_3521_ = (_e2168_ == 0u);
                                                                    }
                                                                    let _e2172_ = phi_3521_;
                                                                    phi_3527_ = bitcast<f32>(select(_e2167_, 0u, _e2172_));
                                                                } else {
                                                                    phi_3527_ = 0f;
                                                                }
                                                                let _e2176_ = phi_3527_;
                                                                phi_11374_ = _e2154_;
                                                                phi_3812_ = _e2176_;
                                                            } else {
                                                                let _e2178_ = ((_e2160_ & 1u) != 0u);
                                                                if (_e1432_ == 1u) {
                                                                    if _e2178_ {
                                                                        let _e2183_ = (((_e2160_ + 15u) >> bitcast<u32>(1i)) - _e1449_);
                                                                        if (_e2183_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e2186_ = buf_r[_e2183_];
                                                                        let _e2188_ = bitcast<u32>((0.5f * _e2186_));
                                                                        let _e2189_ = (_e2188_ & 2139095040u);
                                                                        if (_e2189_ == 2139095040u) {
                                                                            phi_3558_ = true;
                                                                        } else {
                                                                            phi_3558_ = (_e2189_ == 0u);
                                                                        }
                                                                        let _e2193_ = phi_3558_;
                                                                        phi_11379_ = _e2154_;
                                                                        phi_3622_ = bitcast<f32>(select(_e2188_, 0u, _e2193_));
                                                                    } else {
                                                                        local_6_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                        let _e2198_ = ((_e2160_ >> bitcast<u32>(1i)) - _e1449_);
                                                                        phi_3567_ = 0u;
                                                                        phi_3570_ = 0f;
                                                                        loop {
                                                                            let _e2200_ = phi_3567_;
                                                                            let _e2202_ = phi_3570_;
                                                                            local_53_ = _e2202_;
                                                                            let _e2203_ = (_e2200_ < 8u);
                                                                            if _e2203_ {
                                                                                if _e2203_ {
                                                                                } else {
                                                                                    phi_11300_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2205_ = local_6_[_e2200_];
                                                                                let _e2206_ = (_e2198_ + _e2200_);
                                                                                if (_e2206_ < 320u) {
                                                                                } else {
                                                                                    phi_11300_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2209_ = buf_r[_e2206_];
                                                                                let _e2211_ = ((_e2198_ + 15u) - _e2200_);
                                                                                if (_e2211_ < 320u) {
                                                                                } else {
                                                                                    phi_11300_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2214_ = buf_r[_e2211_];
                                                                                phi_3568_ = (_e2200_ + 1u);
                                                                                phi_3571_ = (_e2202_ + (_e2205_ * (_e2209_ + _e2214_)));
                                                                            } else {
                                                                                phi_3568_ = u32();
                                                                                phi_3571_ = f32();
                                                                            }
                                                                            let _e2220_ = phi_3568_;
                                                                            let _e2222_ = phi_3571_;
                                                                            phi_3567_ = _e2220_;
                                                                            phi_3570_ = _e2222_;
                                                                            phi_11300_ = _e2154_;
                                                                            if !(_e2203_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e2225_ = phi_11300_;
                                                                        if _e2225_ {
                                                                            break;
                                                                        }
                                                                        let _e2227_ = local_53_;
                                                                        let _e2228_ = bitcast<u32>(_e2227_);
                                                                        let _e2229_ = (_e2228_ & 2139095040u);
                                                                        if (_e2229_ == 2139095040u) {
                                                                            phi_3616_ = true;
                                                                        } else {
                                                                            phi_3616_ = (_e2229_ == 0u);
                                                                        }
                                                                        let _e2233_ = phi_3616_;
                                                                        phi_11379_ = _e2225_;
                                                                        phi_3622_ = bitcast<f32>(select(_e2228_, 0u, _e2233_));
                                                                    }
                                                                    let _e2237_ = phi_11379_;
                                                                    let _e2239_ = phi_3622_;
                                                                    phi_11378_ = _e2237_;
                                                                    phi_3811_ = _e2239_;
                                                                } else {
                                                                    if (_e1432_ == 2u) {
                                                                        if _e2178_ {
                                                                            let _e2244_ = (((_e2160_ + 31u) >> bitcast<u32>(1i)) - _e1449_);
                                                                            if (_e2244_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e2247_ = buf_r[_e2244_];
                                                                            let _e2249_ = bitcast<u32>((0.5f * _e2247_));
                                                                            let _e2250_ = (_e2249_ & 2139095040u);
                                                                            if (_e2250_ == 2139095040u) {
                                                                                phi_3651_ = true;
                                                                            } else {
                                                                                phi_3651_ = (_e2250_ == 0u);
                                                                            }
                                                                            let _e2254_ = phi_3651_;
                                                                            phi_11385_ = _e2154_;
                                                                            phi_3715_ = bitcast<f32>(select(_e2249_, 0u, _e2254_));
                                                                        } else {
                                                                            local_7_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                            let _e2259_ = ((_e2160_ >> bitcast<u32>(1i)) - _e1449_);
                                                                            phi_3660_ = 0u;
                                                                            phi_3663_ = 0f;
                                                                            loop {
                                                                                let _e2261_ = phi_3660_;
                                                                                let _e2263_ = phi_3663_;
                                                                                local_54_ = _e2263_;
                                                                                let _e2264_ = (_e2261_ < 16u);
                                                                                if _e2264_ {
                                                                                    if _e2264_ {
                                                                                    } else {
                                                                                        phi_11297_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e2266_ = local_7_[_e2261_];
                                                                                    let _e2267_ = (_e2259_ + _e2261_);
                                                                                    if (_e2267_ < 320u) {
                                                                                    } else {
                                                                                        phi_11297_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e2270_ = buf_r[_e2267_];
                                                                                    let _e2272_ = ((_e2259_ + 31u) - _e2261_);
                                                                                    if (_e2272_ < 320u) {
                                                                                    } else {
                                                                                        phi_11297_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e2275_ = buf_r[_e2272_];
                                                                                    phi_3661_ = (_e2261_ + 1u);
                                                                                    phi_3664_ = (_e2263_ + (_e2266_ * (_e2270_ + _e2275_)));
                                                                                } else {
                                                                                    phi_3661_ = u32();
                                                                                    phi_3664_ = f32();
                                                                                }
                                                                                let _e2281_ = phi_3661_;
                                                                                let _e2283_ = phi_3664_;
                                                                                phi_3660_ = _e2281_;
                                                                                phi_3663_ = _e2283_;
                                                                                phi_11297_ = _e2154_;
                                                                                if !(_e2264_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e2286_ = phi_11297_;
                                                                            if _e2286_ {
                                                                                break;
                                                                            }
                                                                            let _e2288_ = local_54_;
                                                                            let _e2289_ = bitcast<u32>(_e2288_);
                                                                            let _e2290_ = (_e2289_ & 2139095040u);
                                                                            if (_e2290_ == 2139095040u) {
                                                                                phi_3709_ = true;
                                                                            } else {
                                                                                phi_3709_ = (_e2290_ == 0u);
                                                                            }
                                                                            let _e2294_ = phi_3709_;
                                                                            phi_11385_ = _e2286_;
                                                                            phi_3715_ = bitcast<f32>(select(_e2289_, 0u, _e2294_));
                                                                        }
                                                                        let _e2298_ = phi_11385_;
                                                                        let _e2300_ = phi_3715_;
                                                                        phi_11384_ = _e2298_;
                                                                        phi_3810_ = _e2300_;
                                                                    } else {
                                                                        if _e1433_ {
                                                                            if _e2178_ {
                                                                                let _e2304_ = (((_e2160_ + 11u) >> bitcast<u32>(1i)) - _e1449_);
                                                                                if (_e2304_ < 320u) {
                                                                                } else {
                                                                                    break;
                                                                                }
                                                                                let _e2307_ = buf_r[_e2304_];
                                                                                let _e2309_ = bitcast<u32>((0.5f * _e2307_));
                                                                                let _e2310_ = (_e2309_ & 2139095040u);
                                                                                if (_e2310_ == 2139095040u) {
                                                                                    phi_3744_ = true;
                                                                                } else {
                                                                                    phi_3744_ = (_e2310_ == 0u);
                                                                                }
                                                                                let _e2314_ = phi_3744_;
                                                                                phi_11391_ = _e2154_;
                                                                                phi_3808_ = bitcast<f32>(select(_e2309_, 0u, _e2314_));
                                                                            } else {
                                                                                local_8_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                                let _e2319_ = ((_e2160_ >> bitcast<u32>(1i)) - _e1449_);
                                                                                phi_3753_ = 0u;
                                                                                phi_3756_ = 0f;
                                                                                loop {
                                                                                    let _e2321_ = phi_3753_;
                                                                                    let _e2323_ = phi_3756_;
                                                                                    local_55_ = _e2323_;
                                                                                    let _e2324_ = (_e2321_ < 6u);
                                                                                    if _e2324_ {
                                                                                        if _e2324_ {
                                                                                        } else {
                                                                                            phi_11269_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e2326_ = local_8_[_e2321_];
                                                                                        let _e2327_ = (_e2319_ + _e2321_);
                                                                                        if (_e2327_ < 320u) {
                                                                                        } else {
                                                                                            phi_11269_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e2330_ = buf_r[_e2327_];
                                                                                        let _e2332_ = ((_e2319_ + 11u) - _e2321_);
                                                                                        if (_e2332_ < 320u) {
                                                                                        } else {
                                                                                            phi_11269_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e2335_ = buf_r[_e2332_];
                                                                                        phi_3754_ = (_e2321_ + 1u);
                                                                                        phi_3757_ = (_e2323_ + (_e2326_ * (_e2330_ + _e2335_)));
                                                                                    } else {
                                                                                        phi_3754_ = u32();
                                                                                        phi_3757_ = f32();
                                                                                    }
                                                                                    let _e2341_ = phi_3754_;
                                                                                    let _e2343_ = phi_3757_;
                                                                                    phi_3753_ = _e2341_;
                                                                                    phi_3756_ = _e2343_;
                                                                                    phi_11269_ = _e2154_;
                                                                                    if !(_e2324_) {
                                                                                        break;
                                                                                    }
                                                                                }
                                                                                let _e2346_ = phi_11269_;
                                                                                if _e2346_ {
                                                                                    break;
                                                                                }
                                                                                let _e2348_ = local_55_;
                                                                                let _e2349_ = bitcast<u32>(_e2348_);
                                                                                let _e2350_ = (_e2349_ & 2139095040u);
                                                                                if (_e2350_ == 2139095040u) {
                                                                                    phi_3802_ = true;
                                                                                } else {
                                                                                    phi_3802_ = (_e2350_ == 0u);
                                                                                }
                                                                                let _e2354_ = phi_3802_;
                                                                                phi_11391_ = _e2346_;
                                                                                phi_3808_ = bitcast<f32>(select(_e2349_, 0u, _e2354_));
                                                                            }
                                                                            let _e2358_ = phi_11391_;
                                                                            let _e2360_ = phi_3808_;
                                                                            phi_11390_ = _e2358_;
                                                                            phi_3809_ = _e2360_;
                                                                        } else {
                                                                            phi_11390_ = _e2154_;
                                                                            phi_3809_ = 0f;
                                                                        }
                                                                        let _e2362_ = phi_11390_;
                                                                        let _e2364_ = phi_3809_;
                                                                        phi_11384_ = _e2362_;
                                                                        phi_3810_ = _e2364_;
                                                                    }
                                                                    let _e2366_ = phi_11384_;
                                                                    let _e2368_ = phi_3810_;
                                                                    phi_11378_ = _e2366_;
                                                                    phi_3811_ = _e2368_;
                                                                }
                                                                let _e2370_ = phi_11378_;
                                                                let _e2372_ = phi_3811_;
                                                                phi_11374_ = _e2370_;
                                                                phi_3812_ = _e2372_;
                                                            }
                                                            let _e2374_ = phi_11374_;
                                                            let _e2376_ = phi_3812_;
                                                            phi_11373_ = _e2374_;
                                                            phi_3813_ = _e2376_;
                                                        } else {
                                                            phi_11373_ = _e2154_;
                                                            phi_3813_ = f32();
                                                        }
                                                        let _e2378_ = phi_11373_;
                                                        let _e2380_ = phi_3813_;
                                                        phi_11372_ = _e2378_;
                                                        phi_3815_ = _e2380_;
                                                        phi_3816_ = select(true, false, _e2161_);
                                                    }
                                                    let _e2383_ = phi_11372_;
                                                    let _e2385_ = phi_3815_;
                                                    let _e2387_ = phi_3816_;
                                                    phi_11371_ = _e2383_;
                                                    phi_3817_ = _e2385_;
                                                    phi_3818_ = _e2387_;
                                                } else {
                                                    phi_11371_ = _e2154_;
                                                    phi_3817_ = f32();
                                                    phi_3818_ = true;
                                                }
                                                let _e2389_ = phi_11371_;
                                                let _e2391_ = phi_3817_;
                                                let _e2393_ = phi_3818_;
                                                workgroupBarrier();
                                                let _e2395_ = (_e1444_ * 16u);
                                                let _e2396_ = (_e2395_ < _e130_);
                                                if _e2396_ {
                                                    if _e2396_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2399_ = readout_params.member[_e2395_];
                                                    phi_3835_ = _e2399_;
                                                } else {
                                                    phi_3835_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2401_ = phi_3835_;
                                                let _e2402_ = (_e2395_ + 1u);
                                                let _e2403_ = (_e2402_ < _e130_);
                                                if _e2403_ {
                                                    if _e2403_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2406_ = readout_params.member[_e2402_];
                                                    phi_3848_ = _e2406_;
                                                } else {
                                                    phi_3848_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2408_ = phi_3848_;
                                                let _e2409_ = (_e2395_ + 2u);
                                                let _e2410_ = (_e2409_ < _e130_);
                                                if _e2410_ {
                                                    if _e2410_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2413_ = readout_params.member[_e2409_];
                                                    phi_3861_ = _e2413_;
                                                } else {
                                                    phi_3861_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2415_ = phi_3861_;
                                                local_18_[0] = _e2401_;
                                                local_18_[1] = _e2408_;
                                                local_18_[2] = _e2415_;
                                                let _e2419_ = (_e2395_ + 3u);
                                                let _e2420_ = (_e2419_ < _e130_);
                                                if _e2420_ {
                                                    if _e2420_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2423_ = readout_params.member[_e2419_];
                                                    phi_3877_ = _e2423_;
                                                } else {
                                                    phi_3877_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2425_ = phi_3877_;
                                                let _e2426_ = (_e2395_ + 4u);
                                                let _e2427_ = (_e2426_ < _e130_);
                                                if _e2427_ {
                                                    if _e2427_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2430_ = readout_params.member[_e2426_];
                                                    phi_3890_ = _e2430_;
                                                } else {
                                                    phi_3890_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2432_ = phi_3890_;
                                                let _e2433_ = (_e2395_ + 5u);
                                                let _e2434_ = (_e2433_ < _e130_);
                                                if _e2434_ {
                                                    if _e2434_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2437_ = readout_params.member[_e2433_];
                                                    phi_3903_ = _e2437_;
                                                } else {
                                                    phi_3903_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2439_ = phi_3903_;
                                                let _e2440_ = (_e2395_ + 6u);
                                                let _e2441_ = (_e2440_ < _e130_);
                                                if _e2441_ {
                                                    if _e2441_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2444_ = readout_params.member[_e2440_];
                                                    phi_3916_ = _e2444_;
                                                } else {
                                                    phi_3916_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2446_ = phi_3916_;
                                                let _e2447_ = (_e2395_ + 7u);
                                                let _e2448_ = (_e2447_ < _e130_);
                                                if _e2448_ {
                                                    if _e2448_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2451_ = readout_params.member[_e2447_];
                                                    phi_3929_ = _e2451_;
                                                } else {
                                                    phi_3929_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2453_ = phi_3929_;
                                                let _e2454_ = (_e2395_ + 8u);
                                                let _e2455_ = (_e2454_ < _e130_);
                                                if _e2455_ {
                                                    if _e2455_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2458_ = readout_params.member[_e2454_];
                                                    phi_3942_ = _e2458_;
                                                } else {
                                                    phi_3942_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2460_ = phi_3942_;
                                                local_19_[0] = _e2446_;
                                                local_19_[1] = _e2453_;
                                                local_19_[2] = _e2460_;
                                                let _e2464_ = (_e2395_ + 9u);
                                                let _e2465_ = (_e2464_ < _e130_);
                                                if _e2465_ {
                                                    if _e2465_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2468_ = readout_params.member[_e2464_];
                                                    phi_3958_ = _e2468_;
                                                } else {
                                                    phi_3958_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2470_ = phi_3958_;
                                                let _e2471_ = (_e2395_ + 10u);
                                                let _e2472_ = (_e2471_ < _e130_);
                                                if _e2472_ {
                                                    if _e2472_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2475_ = readout_params.member[_e2471_];
                                                    phi_3971_ = _e2475_;
                                                } else {
                                                    phi_3971_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2477_ = phi_3971_;
                                                let _e2478_ = (_e2395_ + 11u);
                                                let _e2479_ = (_e2478_ < _e130_);
                                                if _e2479_ {
                                                    if _e2479_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2482_ = readout_params.member[_e2478_];
                                                    phi_3984_ = _e2482_;
                                                } else {
                                                    phi_3984_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2484_ = phi_3984_;
                                                let _e2485_ = (_e2395_ + 12u);
                                                let _e2486_ = (_e2485_ < _e130_);
                                                if _e2486_ {
                                                    if _e2486_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2489_ = readout_params.member[_e2485_];
                                                    phi_3997_ = _e2489_;
                                                } else {
                                                    phi_3997_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2491_ = phi_3997_;
                                                let _e2493_ = bitcast<u32>(_e2491_.x);
                                                let _e2494_ = (_e2493_ & 2139095040u);
                                                if (_e2494_ == 2139095040u) {
                                                    phi_4009_ = true;
                                                } else {
                                                    phi_4009_ = (_e2494_ == 0u);
                                                }
                                                let _e2498_ = phi_4009_;
                                                let _e2500_ = bitcast<f32>(select(_e2493_, 0u, _e2498_));
                                                if _e1486_ {
                                                    let _e2501_ = (_e1444_ * _e143_);
                                                    let _e2503_ = ((_e2501_ + _e1485_) * _e1445_);
                                                    let _e2504_ = (_e2503_ < _e126_);
                                                    if _e2504_ {
                                                        if _e2504_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e2507_ = l2_taps.member[_e2503_];
                                                        phi_4036_ = _e2507_;
                                                    } else {
                                                        phi_4036_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e2509_ = phi_4036_;
                                                    let _e2510_ = (_e2503_ + 1u);
                                                    let _e2511_ = (_e2510_ < _e126_);
                                                    if _e2511_ {
                                                        if _e2511_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e2514_ = l2_taps.member[_e2510_];
                                                        phi_4049_ = _e2514_;
                                                    } else {
                                                        phi_4049_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e2516_ = phi_4049_;
                                                    let _e2517_ = (_e2503_ + 2u);
                                                    let _e2518_ = (_e2517_ < _e126_);
                                                    if _e2518_ {
                                                        if _e2518_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e2521_ = l2_taps.member[_e2517_];
                                                        phi_4062_ = _e2521_;
                                                    } else {
                                                        phi_4062_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e2523_ = phi_4062_;
                                                    let _e2524_ = (_e2503_ < _e128_);
                                                    if _e2524_ {
                                                        if _e2524_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e2527_ = l4_taps.member[_e2503_];
                                                        phi_4074_ = _e2527_;
                                                    } else {
                                                        phi_4074_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e2529_ = phi_4074_;
                                                    let _e2530_ = (_e2510_ < _e128_);
                                                    if _e2530_ {
                                                        if _e2530_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e2533_ = l4_taps.member[_e2510_];
                                                        phi_4087_ = _e2533_;
                                                    } else {
                                                        phi_4087_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e2535_ = phi_4087_;
                                                    let _e2536_ = (_e2517_ < _e128_);
                                                    if _e2536_ {
                                                        if _e2536_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e2539_ = l4_taps.member[_e2517_];
                                                        phi_4100_ = _e2539_;
                                                    } else {
                                                        phi_4100_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e2541_ = phi_4100_;
                                                    let _e2542_ = (_e1705_ * _e2500_);
                                                    let _e2543_ = (select(_e2156_, 0f, _e2158_) * _e2500_);
                                                    let _e2599_ = (_e1485_ >= _e1434_);
                                                    if _e2599_ {
                                                        let _e2602_ = ((_e2501_ + (_e1485_ - _e1434_)) * _e1445_);
                                                        let _e2603_ = (_e2602_ < _e126_);
                                                        if _e2603_ {
                                                            if _e2603_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2606_ = l2_taps.member[_e2602_];
                                                            phi_4177_ = _e2606_;
                                                        } else {
                                                            phi_4177_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2608_ = phi_4177_;
                                                        let _e2609_ = (_e2602_ + 1u);
                                                        let _e2610_ = (_e2609_ < _e126_);
                                                        if _e2610_ {
                                                            if _e2610_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2613_ = l2_taps.member[_e2609_];
                                                            phi_4190_ = _e2613_;
                                                        } else {
                                                            phi_4190_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2615_ = phi_4190_;
                                                        let _e2616_ = (_e2602_ + 2u);
                                                        let _e2617_ = (_e2616_ < _e126_);
                                                        if _e2617_ {
                                                            if _e2617_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2620_ = l2_taps.member[_e2616_];
                                                            phi_4203_ = _e2620_;
                                                        } else {
                                                            phi_4203_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2622_ = phi_4203_;
                                                        let _e2623_ = local_18_[0];
                                                        let _e2624_ = local_18_[1];
                                                        let _e2625_ = local_18_[2];
                                                        phi_4257_ = (((((_e2608_.x * _e2623_.x) + (_e2615_.x * _e2624_.x)) + (_e2622_.x * _e2625_.x)) + (((_e2608_.y * _e2623_.y) + (_e2615_.y * _e2624_.y)) + (_e2622_.y * _e2625_.y))) + ((((_e2608_.z * _e2623_.z) + (_e2615_.z * _e2624_.z)) + (_e2622_.z * _e2625_.z)) + (((_e2608_.w * _e2623_.w) + (_e2615_.w * _e2624_.w)) + (_e2622_.w * _e2625_.w))));
                                                    } else {
                                                        phi_4257_ = 0f;
                                                    }
                                                    let _e2674_ = phi_4257_;
                                                    let _e2676_ = (_e1705_ * (_e2674_ + (((((_e2529_.x * _e2425_.x) + (_e2535_.x * _e2432_.x)) + (_e2541_.x * _e2439_.x)) + (((_e2529_.y * _e2425_.y) + (_e2535_.y * _e2432_.y)) + (_e2541_.y * _e2439_.y))) + ((((_e2529_.z * _e2425_.z) + (_e2535_.z * _e2432_.z)) + (_e2541_.z * _e2439_.z)) + (((_e2529_.w * _e2425_.w) + (_e2535_.w * _e2432_.w)) + (_e2541_.w * _e2439_.w))))));
                                                    let _e2681_ = bitcast<u32>((_e2425_.x * _e2542_));
                                                    let _e2682_ = (_e2681_ & 2139095040u);
                                                    if (_e2682_ == 2139095040u) {
                                                        phi_4279_ = true;
                                                    } else {
                                                        phi_4279_ = (_e2682_ == 0u);
                                                    }
                                                    let _e2686_ = phi_4279_;
                                                    let _e2689_ = bitcast<u32>((_e2425_.y * _e2542_));
                                                    let _e2690_ = (_e2689_ & 2139095040u);
                                                    if (_e2690_ == 2139095040u) {
                                                        phi_4295_ = true;
                                                    } else {
                                                        phi_4295_ = (_e2690_ == 0u);
                                                    }
                                                    let _e2694_ = phi_4295_;
                                                    let _e2697_ = bitcast<u32>((_e2425_.z * _e2542_));
                                                    let _e2698_ = (_e2697_ & 2139095040u);
                                                    if (_e2698_ == 2139095040u) {
                                                        phi_4311_ = true;
                                                    } else {
                                                        phi_4311_ = (_e2698_ == 0u);
                                                    }
                                                    let _e2702_ = phi_4311_;
                                                    let _e2705_ = bitcast<u32>((_e2425_.w * _e2542_));
                                                    let _e2706_ = (_e2705_ & 2139095040u);
                                                    if (_e2706_ == 2139095040u) {
                                                        phi_4327_ = true;
                                                    } else {
                                                        phi_4327_ = (_e2706_ == 0u);
                                                    }
                                                    let _e2710_ = phi_4327_;
                                                    let _e2714_ = (_e2503_ < _e136_);
                                                    if _e2714_ {
                                                        if _e2714_ {
                                                        } else {
                                                            break;
                                                        }
                                                        l4_adj_out.member[_e2503_] = vec4<f32>(bitcast<f32>(select(_e2681_, 0u, _e2686_)), bitcast<f32>(select(_e2689_, 0u, _e2694_)), bitcast<f32>(select(_e2697_, 0u, _e2702_)), bitcast<f32>(select(_e2705_, 0u, _e2710_)));
                                                    }
                                                    let _e2721_ = bitcast<u32>((_e2432_.x * _e2542_));
                                                    let _e2722_ = (_e2721_ & 2139095040u);
                                                    if (_e2722_ == 2139095040u) {
                                                        phi_4363_ = true;
                                                    } else {
                                                        phi_4363_ = (_e2722_ == 0u);
                                                    }
                                                    let _e2726_ = phi_4363_;
                                                    let _e2729_ = bitcast<u32>((_e2432_.y * _e2542_));
                                                    let _e2730_ = (_e2729_ & 2139095040u);
                                                    if (_e2730_ == 2139095040u) {
                                                        phi_4379_ = true;
                                                    } else {
                                                        phi_4379_ = (_e2730_ == 0u);
                                                    }
                                                    let _e2734_ = phi_4379_;
                                                    let _e2737_ = bitcast<u32>((_e2432_.z * _e2542_));
                                                    let _e2738_ = (_e2737_ & 2139095040u);
                                                    if (_e2738_ == 2139095040u) {
                                                        phi_4395_ = true;
                                                    } else {
                                                        phi_4395_ = (_e2738_ == 0u);
                                                    }
                                                    let _e2742_ = phi_4395_;
                                                    let _e2745_ = bitcast<u32>((_e2432_.w * _e2542_));
                                                    let _e2746_ = (_e2745_ & 2139095040u);
                                                    if (_e2746_ == 2139095040u) {
                                                        phi_4411_ = true;
                                                    } else {
                                                        phi_4411_ = (_e2746_ == 0u);
                                                    }
                                                    let _e2750_ = phi_4411_;
                                                    let _e2754_ = (_e2510_ < _e136_);
                                                    if _e2754_ {
                                                        if _e2754_ {
                                                        } else {
                                                            break;
                                                        }
                                                        l4_adj_out.member[_e2510_] = vec4<f32>(bitcast<f32>(select(_e2721_, 0u, _e2726_)), bitcast<f32>(select(_e2729_, 0u, _e2734_)), bitcast<f32>(select(_e2737_, 0u, _e2742_)), bitcast<f32>(select(_e2745_, 0u, _e2750_)));
                                                    }
                                                    let _e2761_ = bitcast<u32>((_e2439_.x * _e2542_));
                                                    let _e2762_ = (_e2761_ & 2139095040u);
                                                    if (_e2762_ == 2139095040u) {
                                                        phi_4447_ = true;
                                                    } else {
                                                        phi_4447_ = (_e2762_ == 0u);
                                                    }
                                                    let _e2766_ = phi_4447_;
                                                    let _e2769_ = bitcast<u32>((_e2439_.y * _e2542_));
                                                    let _e2770_ = (_e2769_ & 2139095040u);
                                                    if (_e2770_ == 2139095040u) {
                                                        phi_4463_ = true;
                                                    } else {
                                                        phi_4463_ = (_e2770_ == 0u);
                                                    }
                                                    let _e2774_ = phi_4463_;
                                                    let _e2777_ = bitcast<u32>((_e2439_.z * _e2542_));
                                                    let _e2778_ = (_e2777_ & 2139095040u);
                                                    if (_e2778_ == 2139095040u) {
                                                        phi_4479_ = true;
                                                    } else {
                                                        phi_4479_ = (_e2778_ == 0u);
                                                    }
                                                    let _e2782_ = phi_4479_;
                                                    let _e2785_ = bitcast<u32>((_e2439_.w * _e2542_));
                                                    let _e2786_ = (_e2785_ & 2139095040u);
                                                    if (_e2786_ == 2139095040u) {
                                                        phi_4495_ = true;
                                                    } else {
                                                        phi_4495_ = (_e2786_ == 0u);
                                                    }
                                                    let _e2790_ = phi_4495_;
                                                    let _e2794_ = (_e2517_ < _e136_);
                                                    if _e2794_ {
                                                        if _e2794_ {
                                                        } else {
                                                            break;
                                                        }
                                                        l4_adj_out.member[_e2517_] = vec4<f32>(bitcast<f32>(select(_e2761_, 0u, _e2766_)), bitcast<f32>(select(_e2769_, 0u, _e2774_)), bitcast<f32>(select(_e2777_, 0u, _e2782_)), bitcast<f32>(select(_e2785_, 0u, _e2790_)));
                                                    }
                                                    phi_4513_ = 0u;
                                                    loop {
                                                        let _e2798_ = phi_4513_;
                                                        let _e2799_ = (_e2798_ < 3u);
                                                        if _e2799_ {
                                                            if _e2799_ {
                                                            } else {
                                                                phi_11303_ = true;
                                                                break;
                                                            }
                                                            let _e2801_ = local_18_[_e2798_];
                                                            let _e2810_ = bitcast<u32>((_e2801_.x * _e2543_));
                                                            let _e2811_ = (_e2810_ & 2139095040u);
                                                            if (_e2811_ == 2139095040u) {
                                                                phi_4547_ = true;
                                                            } else {
                                                                phi_4547_ = (_e2811_ == 0u);
                                                            }
                                                            let _e2815_ = phi_4547_;
                                                            let _e2818_ = bitcast<u32>((_e2801_.y * _e2543_));
                                                            let _e2819_ = (_e2818_ & 2139095040u);
                                                            if (_e2819_ == 2139095040u) {
                                                                phi_4563_ = true;
                                                            } else {
                                                                phi_4563_ = (_e2819_ == 0u);
                                                            }
                                                            let _e2823_ = phi_4563_;
                                                            let _e2826_ = bitcast<u32>((_e2801_.z * _e2543_));
                                                            let _e2827_ = (_e2826_ & 2139095040u);
                                                            if (_e2827_ == 2139095040u) {
                                                                phi_4579_ = true;
                                                            } else {
                                                                phi_4579_ = (_e2827_ == 0u);
                                                            }
                                                            let _e2831_ = phi_4579_;
                                                            let _e2834_ = bitcast<u32>((_e2801_.w * _e2543_));
                                                            let _e2835_ = (_e2834_ & 2139095040u);
                                                            if (_e2835_ == 2139095040u) {
                                                                phi_4595_ = true;
                                                            } else {
                                                                phi_4595_ = (_e2835_ == 0u);
                                                            }
                                                            let _e2839_ = phi_4595_;
                                                            let _e2843_ = ((_e2503_ + _e2798_) * 4u);
                                                            let _e2844_ = (_e2843_ < _e134_);
                                                            if _e2844_ {
                                                                if _e2844_ {
                                                                } else {
                                                                    phi_11303_ = true;
                                                                    break;
                                                                }
                                                                primary_out.member[_e2843_] = bitcast<f32>(select(_e2810_, 0u, _e2815_));
                                                            }
                                                            let _e2847_ = (_e2843_ + 1u);
                                                            let _e2848_ = (_e2847_ < _e134_);
                                                            if _e2848_ {
                                                                if _e2848_ {
                                                                } else {
                                                                    phi_11303_ = true;
                                                                    break;
                                                                }
                                                                primary_out.member[_e2847_] = bitcast<f32>(select(_e2818_, 0u, _e2823_));
                                                            }
                                                            let _e2851_ = (_e2843_ + 2u);
                                                            let _e2852_ = (_e2851_ < _e134_);
                                                            if _e2852_ {
                                                                if _e2852_ {
                                                                } else {
                                                                    phi_11303_ = true;
                                                                    break;
                                                                }
                                                                primary_out.member[_e2851_] = bitcast<f32>(select(_e2826_, 0u, _e2831_));
                                                            }
                                                            let _e2855_ = (_e2843_ + 3u);
                                                            let _e2856_ = (_e2855_ < _e134_);
                                                            if _e2856_ {
                                                                if _e2856_ {
                                                                } else {
                                                                    phi_11303_ = true;
                                                                    break;
                                                                }
                                                                primary_out.member[_e2855_] = bitcast<f32>(select(_e2834_, 0u, _e2839_));
                                                            }
                                                            phi_4514_ = (_e2798_ + 1u);
                                                        } else {
                                                            phi_4514_ = u32();
                                                        }
                                                        let _e2861_ = phi_4514_;
                                                        phi_4513_ = _e2861_;
                                                        phi_11303_ = _e2389_;
                                                        if !(_e2799_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e2864_ = phi_11303_;
                                                    if _e2864_ {
                                                        break;
                                                    }
                                                    if _e1429_ {
                                                        phi_11457_ = _e2864_;
                                                        phi_5277_ = _e2676_;
                                                        phi_5278_ = array<vec4<f32>, 3>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                                        phi_5279_ = array<vec4<f32>, 3>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                                    } else {
                                                        let _e2865_ = (_e2503_ + 3u);
                                                        let _e2866_ = (_e2865_ < _e126_);
                                                        if _e2866_ {
                                                            if _e2866_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2869_ = l2_taps.member[_e2865_];
                                                            phi_4662_ = _e2869_;
                                                        } else {
                                                            phi_4662_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2871_ = phi_4662_;
                                                        let _e2872_ = (_e2503_ + 4u);
                                                        let _e2873_ = (_e2872_ < _e126_);
                                                        if _e2873_ {
                                                            if _e2873_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2876_ = l2_taps.member[_e2872_];
                                                            phi_4675_ = _e2876_;
                                                        } else {
                                                            phi_4675_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2878_ = phi_4675_;
                                                        let _e2879_ = (_e2503_ + 5u);
                                                        let _e2880_ = (_e2879_ < _e126_);
                                                        if _e2880_ {
                                                            if _e2880_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2883_ = l2_taps.member[_e2879_];
                                                            phi_4688_ = _e2883_;
                                                        } else {
                                                            phi_4688_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2885_ = phi_4688_;
                                                        let _e2886_ = (_e2865_ < _e128_);
                                                        if _e2886_ {
                                                            if _e2886_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2889_ = l4_taps.member[_e2865_];
                                                            phi_4701_ = _e2889_;
                                                        } else {
                                                            phi_4701_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2891_ = phi_4701_;
                                                        let _e2892_ = (_e2872_ < _e128_);
                                                        if _e2892_ {
                                                            if _e2892_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2895_ = l4_taps.member[_e2872_];
                                                            phi_4714_ = _e2895_;
                                                        } else {
                                                            phi_4714_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2897_ = phi_4714_;
                                                        let _e2898_ = (_e2879_ < _e128_);
                                                        if _e2898_ {
                                                            if _e2898_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2901_ = l4_taps.member[_e2879_];
                                                            phi_4727_ = _e2901_;
                                                        } else {
                                                            phi_4727_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2903_ = phi_4727_;
                                                        let _e2904_ = (_e1930_ * _e2500_);
                                                        let _e2905_ = (select(_e2391_, 0f, _e2393_) * _e2500_);
                                                        if _e2599_ {
                                                            let _e2963_ = ((_e2501_ + (_e1485_ - _e1434_)) * _e1445_);
                                                            let _e2964_ = (_e2963_ + 3u);
                                                            let _e2965_ = (_e2964_ < _e126_);
                                                            if _e2965_ {
                                                                if _e2965_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e2968_ = l2_taps.member[_e2964_];
                                                                phi_4805_ = _e2968_;
                                                            } else {
                                                                phi_4805_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e2970_ = phi_4805_;
                                                            let _e2971_ = (_e2963_ + 4u);
                                                            let _e2972_ = (_e2971_ < _e126_);
                                                            if _e2972_ {
                                                                if _e2972_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e2975_ = l2_taps.member[_e2971_];
                                                                phi_4818_ = _e2975_;
                                                            } else {
                                                                phi_4818_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e2977_ = phi_4818_;
                                                            let _e2978_ = (_e2963_ + 5u);
                                                            let _e2979_ = (_e2978_ < _e126_);
                                                            if _e2979_ {
                                                                if _e2979_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e2982_ = l2_taps.member[_e2978_];
                                                                phi_4831_ = _e2982_;
                                                            } else {
                                                                phi_4831_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e2984_ = phi_4831_;
                                                            let _e2985_ = local_19_[0];
                                                            let _e2986_ = local_19_[1];
                                                            let _e2987_ = local_19_[2];
                                                            phi_4885_ = (((((_e2970_.x * _e2985_.x) + (_e2977_.x * _e2986_.x)) + (_e2984_.x * _e2987_.x)) + (((_e2970_.y * _e2985_.y) + (_e2977_.y * _e2986_.y)) + (_e2984_.y * _e2987_.y))) + ((((_e2970_.z * _e2985_.z) + (_e2977_.z * _e2986_.z)) + (_e2984_.z * _e2987_.z)) + (((_e2970_.w * _e2985_.w) + (_e2977_.w * _e2986_.w)) + (_e2984_.w * _e2987_.w))));
                                                        } else {
                                                            phi_4885_ = 0f;
                                                        }
                                                        let _e3036_ = phi_4885_;
                                                        let _e3044_ = bitcast<u32>((_e2470_.x * _e2904_));
                                                        let _e3045_ = (_e3044_ & 2139095040u);
                                                        if (_e3045_ == 2139095040u) {
                                                            phi_4908_ = true;
                                                        } else {
                                                            phi_4908_ = (_e3045_ == 0u);
                                                        }
                                                        let _e3049_ = phi_4908_;
                                                        let _e3052_ = bitcast<u32>((_e2470_.y * _e2904_));
                                                        let _e3053_ = (_e3052_ & 2139095040u);
                                                        if (_e3053_ == 2139095040u) {
                                                            phi_4924_ = true;
                                                        } else {
                                                            phi_4924_ = (_e3053_ == 0u);
                                                        }
                                                        let _e3057_ = phi_4924_;
                                                        let _e3060_ = bitcast<u32>((_e2470_.z * _e2904_));
                                                        let _e3061_ = (_e3060_ & 2139095040u);
                                                        if (_e3061_ == 2139095040u) {
                                                            phi_4940_ = true;
                                                        } else {
                                                            phi_4940_ = (_e3061_ == 0u);
                                                        }
                                                        let _e3065_ = phi_4940_;
                                                        let _e3068_ = bitcast<u32>((_e2470_.w * _e2904_));
                                                        let _e3069_ = (_e3068_ & 2139095040u);
                                                        if (_e3069_ == 2139095040u) {
                                                            phi_4956_ = true;
                                                        } else {
                                                            phi_4956_ = (_e3069_ == 0u);
                                                        }
                                                        let _e3073_ = phi_4956_;
                                                        let _e3077_ = (_e2865_ < _e136_);
                                                        if _e3077_ {
                                                            if _e3077_ {
                                                            } else {
                                                                break;
                                                            }
                                                            l4_adj_out.member[_e2865_] = vec4<f32>(bitcast<f32>(select(_e3044_, 0u, _e3049_)), bitcast<f32>(select(_e3052_, 0u, _e3057_)), bitcast<f32>(select(_e3060_, 0u, _e3065_)), bitcast<f32>(select(_e3068_, 0u, _e3073_)));
                                                        }
                                                        let _e3084_ = bitcast<u32>((_e2477_.x * _e2904_));
                                                        let _e3085_ = (_e3084_ & 2139095040u);
                                                        if (_e3085_ == 2139095040u) {
                                                            phi_4992_ = true;
                                                        } else {
                                                            phi_4992_ = (_e3085_ == 0u);
                                                        }
                                                        let _e3089_ = phi_4992_;
                                                        let _e3092_ = bitcast<u32>((_e2477_.y * _e2904_));
                                                        let _e3093_ = (_e3092_ & 2139095040u);
                                                        if (_e3093_ == 2139095040u) {
                                                            phi_5008_ = true;
                                                        } else {
                                                            phi_5008_ = (_e3093_ == 0u);
                                                        }
                                                        let _e3097_ = phi_5008_;
                                                        let _e3100_ = bitcast<u32>((_e2477_.z * _e2904_));
                                                        let _e3101_ = (_e3100_ & 2139095040u);
                                                        if (_e3101_ == 2139095040u) {
                                                            phi_5024_ = true;
                                                        } else {
                                                            phi_5024_ = (_e3101_ == 0u);
                                                        }
                                                        let _e3105_ = phi_5024_;
                                                        let _e3108_ = bitcast<u32>((_e2477_.w * _e2904_));
                                                        let _e3109_ = (_e3108_ & 2139095040u);
                                                        if (_e3109_ == 2139095040u) {
                                                            phi_5040_ = true;
                                                        } else {
                                                            phi_5040_ = (_e3109_ == 0u);
                                                        }
                                                        let _e3113_ = phi_5040_;
                                                        let _e3117_ = (_e2872_ < _e136_);
                                                        if _e3117_ {
                                                            if _e3117_ {
                                                            } else {
                                                                break;
                                                            }
                                                            l4_adj_out.member[_e2872_] = vec4<f32>(bitcast<f32>(select(_e3084_, 0u, _e3089_)), bitcast<f32>(select(_e3092_, 0u, _e3097_)), bitcast<f32>(select(_e3100_, 0u, _e3105_)), bitcast<f32>(select(_e3108_, 0u, _e3113_)));
                                                        }
                                                        let _e3124_ = bitcast<u32>((_e2484_.x * _e2904_));
                                                        let _e3125_ = (_e3124_ & 2139095040u);
                                                        if (_e3125_ == 2139095040u) {
                                                            phi_5076_ = true;
                                                        } else {
                                                            phi_5076_ = (_e3125_ == 0u);
                                                        }
                                                        let _e3129_ = phi_5076_;
                                                        let _e3132_ = bitcast<u32>((_e2484_.y * _e2904_));
                                                        let _e3133_ = (_e3132_ & 2139095040u);
                                                        if (_e3133_ == 2139095040u) {
                                                            phi_5092_ = true;
                                                        } else {
                                                            phi_5092_ = (_e3133_ == 0u);
                                                        }
                                                        let _e3137_ = phi_5092_;
                                                        let _e3140_ = bitcast<u32>((_e2484_.z * _e2904_));
                                                        let _e3141_ = (_e3140_ & 2139095040u);
                                                        if (_e3141_ == 2139095040u) {
                                                            phi_5108_ = true;
                                                        } else {
                                                            phi_5108_ = (_e3141_ == 0u);
                                                        }
                                                        let _e3145_ = phi_5108_;
                                                        let _e3148_ = bitcast<u32>((_e2484_.w * _e2904_));
                                                        let _e3149_ = (_e3148_ & 2139095040u);
                                                        if (_e3149_ == 2139095040u) {
                                                            phi_5124_ = true;
                                                        } else {
                                                            phi_5124_ = (_e3149_ == 0u);
                                                        }
                                                        let _e3153_ = phi_5124_;
                                                        let _e3157_ = (_e2879_ < _e136_);
                                                        if _e3157_ {
                                                            if _e3157_ {
                                                            } else {
                                                                break;
                                                            }
                                                            l4_adj_out.member[_e2879_] = vec4<f32>(bitcast<f32>(select(_e3124_, 0u, _e3129_)), bitcast<f32>(select(_e3132_, 0u, _e3137_)), bitcast<f32>(select(_e3140_, 0u, _e3145_)), bitcast<f32>(select(_e3148_, 0u, _e3153_)));
                                                        }
                                                        phi_5142_ = 0u;
                                                        loop {
                                                            let _e3161_ = phi_5142_;
                                                            let _e3162_ = (_e3161_ < 3u);
                                                            if _e3162_ {
                                                                if _e3162_ {
                                                                } else {
                                                                    phi_11396_ = true;
                                                                    break;
                                                                }
                                                                let _e3164_ = local_19_[_e3161_];
                                                                let _e3173_ = bitcast<u32>((_e3164_.x * _e2905_));
                                                                let _e3174_ = (_e3173_ & 2139095040u);
                                                                if (_e3174_ == 2139095040u) {
                                                                    phi_5176_ = true;
                                                                } else {
                                                                    phi_5176_ = (_e3174_ == 0u);
                                                                }
                                                                let _e3178_ = phi_5176_;
                                                                let _e3181_ = bitcast<u32>((_e3164_.y * _e2905_));
                                                                let _e3182_ = (_e3181_ & 2139095040u);
                                                                if (_e3182_ == 2139095040u) {
                                                                    phi_5192_ = true;
                                                                } else {
                                                                    phi_5192_ = (_e3182_ == 0u);
                                                                }
                                                                let _e3186_ = phi_5192_;
                                                                let _e3189_ = bitcast<u32>((_e3164_.z * _e2905_));
                                                                let _e3190_ = (_e3189_ & 2139095040u);
                                                                if (_e3190_ == 2139095040u) {
                                                                    phi_5208_ = true;
                                                                } else {
                                                                    phi_5208_ = (_e3190_ == 0u);
                                                                }
                                                                let _e3194_ = phi_5208_;
                                                                let _e3197_ = bitcast<u32>((_e3164_.w * _e2905_));
                                                                let _e3198_ = (_e3197_ & 2139095040u);
                                                                if (_e3198_ == 2139095040u) {
                                                                    phi_5224_ = true;
                                                                } else {
                                                                    phi_5224_ = (_e3198_ == 0u);
                                                                }
                                                                let _e3202_ = phi_5224_;
                                                                let _e3206_ = ((_e2865_ + _e3161_) * 4u);
                                                                let _e3207_ = (_e3206_ < _e134_);
                                                                if _e3207_ {
                                                                    if _e3207_ {
                                                                    } else {
                                                                        phi_11396_ = true;
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e3206_] = bitcast<f32>(select(_e3173_, 0u, _e3178_));
                                                                }
                                                                let _e3210_ = (_e3206_ + 1u);
                                                                let _e3211_ = (_e3210_ < _e134_);
                                                                if _e3211_ {
                                                                    if _e3211_ {
                                                                    } else {
                                                                        phi_11396_ = true;
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e3210_] = bitcast<f32>(select(_e3181_, 0u, _e3186_));
                                                                }
                                                                let _e3214_ = (_e3206_ + 2u);
                                                                let _e3215_ = (_e3214_ < _e134_);
                                                                if _e3215_ {
                                                                    if _e3215_ {
                                                                    } else {
                                                                        phi_11396_ = true;
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e3214_] = bitcast<f32>(select(_e3189_, 0u, _e3194_));
                                                                }
                                                                let _e3218_ = (_e3206_ + 3u);
                                                                let _e3219_ = (_e3218_ < _e134_);
                                                                if _e3219_ {
                                                                    if _e3219_ {
                                                                    } else {
                                                                        phi_11396_ = true;
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e3218_] = bitcast<f32>(select(_e3197_, 0u, _e3202_));
                                                                }
                                                                phi_5143_ = (_e3161_ + 1u);
                                                            } else {
                                                                phi_5143_ = u32();
                                                            }
                                                            let _e3224_ = phi_5143_;
                                                            phi_5142_ = _e3224_;
                                                            phi_11396_ = _e2864_;
                                                            if !(_e3162_) {
                                                                break;
                                                            }
                                                        }
                                                        let _e3227_ = phi_11396_;
                                                        if _e3227_ {
                                                            break;
                                                        }
                                                        phi_11457_ = _e3227_;
                                                        phi_5277_ = (_e2676_ + (_e1930_ * (_e3036_ + (((((_e2891_.x * _e2470_.x) + (_e2897_.x * _e2477_.x)) + (_e2903_.x * _e2484_.x)) + (((_e2891_.y * _e2470_.y) + (_e2897_.y * _e2477_.y)) + (_e2903_.y * _e2484_.y))) + ((((_e2891_.z * _e2470_.z) + (_e2897_.z * _e2477_.z)) + (_e2903_.z * _e2484_.z)) + (((_e2891_.w * _e2470_.w) + (_e2897_.w * _e2477_.w)) + (_e2903_.w * _e2484_.w)))))));
                                                        phi_5278_ = array<vec4<f32>, 3>((_e2891_ * _e2904_), (_e2897_ * _e2904_), (_e2903_ * _e2904_));
                                                        phi_5279_ = array<vec4<f32>, 3>((_e2871_ * _e2905_), (_e2878_ * _e2905_), (_e2885_ * _e2905_));
                                                    }
                                                    let _e3229_ = phi_11457_;
                                                    let _e3231_ = phi_5277_;
                                                    let _e3233_ = phi_5278_;
                                                    let _e3235_ = phi_5279_;
                                                    phi_11456_ = _e3229_;
                                                    phi_5280_ = _e3231_;
                                                    phi_5281_ = _e3233_;
                                                    phi_5282_ = _e3235_;
                                                    phi_5283_ = array<vec4<f32>, 3>((_e2529_ * _e2542_), (_e2535_ * _e2542_), (_e2541_ * _e2542_));
                                                    phi_5284_ = array<vec4<f32>, 3>((_e2509_ * _e2543_), (_e2516_ * _e2543_), (_e2523_ * _e2543_));
                                                } else {
                                                    phi_11456_ = _e2389_;
                                                    phi_5280_ = 0f;
                                                    phi_5281_ = array<vec4<f32>, 3>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                                    phi_5282_ = array<vec4<f32>, 3>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                                    phi_5283_ = array<vec4<f32>, 3>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                                    phi_5284_ = array<vec4<f32>, 3>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                                }
                                                let _e3237_ = phi_11456_;
                                                let _e3239_ = phi_5280_;
                                                let _e3241_ = phi_5281_;
                                                let _e3243_ = phi_5282_;
                                                let _e3245_ = phi_5283_;
                                                let _e3247_ = phi_5284_;
                                                let _e3253_ = (((_e1444_ * ((_e143_ + 255u) >> bitcast<u32>(8i))) + _e123_.x) * 16u);
                                                let _e3257_ = (_e140_ & 255u);
                                                let _e3258_ = bitcast<u32>(_e3247_[0].x);
                                                let _e3259_ = (_e3258_ & 2139095040u);
                                                if (_e3259_ == 2139095040u) {
                                                    phi_5305_ = true;
                                                } else {
                                                    phi_5305_ = (_e3259_ == 0u);
                                                }
                                                let _e3263_ = phi_5305_;
                                                let _e3266_ = bitcast<u32>(_e3247_[0].y);
                                                let _e3267_ = (_e3266_ & 2139095040u);
                                                if (_e3267_ == 2139095040u) {
                                                    phi_5321_ = true;
                                                } else {
                                                    phi_5321_ = (_e3267_ == 0u);
                                                }
                                                let _e3271_ = phi_5321_;
                                                let _e3274_ = (_e3257_ < 320u);
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3257_] = bitcast<f32>(select(_e3258_, 0u, _e3263_));
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3257_] = bitcast<f32>(select(_e3266_, 0u, _e3271_));
                                                workgroupBarrier();
                                                phi_5340_ = 128u;
                                                loop {
                                                    let _e3278_ = phi_5340_;
                                                    let _e3279_ = (_e3278_ > 0u);
                                                    if _e3279_ {
                                                        if (_e3257_ < _e3278_) {
                                                            let _e3281_ = (_e3257_ + _e3278_);
                                                            let _e3282_ = (_e3281_ < 320u);
                                                            if _e3282_ {
                                                            } else {
                                                                phi_11448_ = true;
                                                                break;
                                                            }
                                                            let _e3284_ = buf_l[_e3281_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11448_ = true;
                                                                break;
                                                            }
                                                            let _e3285_ = buf_l[_e3257_];
                                                            buf_l[_e3257_] = (_e3285_ + _e3284_);
                                                            if _e3282_ {
                                                            } else {
                                                                phi_11448_ = true;
                                                                break;
                                                            }
                                                            let _e3288_ = buf_r[_e3281_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11448_ = true;
                                                                break;
                                                            }
                                                            let _e3289_ = buf_r[_e3257_];
                                                            buf_r[_e3257_] = (_e3289_ + _e3288_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_5341_ = (_e3278_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_5341_ = u32();
                                                    }
                                                    let _e3294_ = phi_5341_;
                                                    phi_5340_ = _e3294_;
                                                    phi_11448_ = _e3237_;
                                                    if !(_e3279_) {
                                                        break;
                                                    }
                                                }
                                                let _e3297_ = phi_11448_;
                                                if _e3297_ {
                                                    break;
                                                }
                                                let _e3299_ = buf_l[0];
                                                let _e3300_ = bitcast<u32>(_e3299_);
                                                let _e3301_ = (_e3300_ & 2139095040u);
                                                if (_e3301_ == 2139095040u) {
                                                    phi_5401_ = true;
                                                } else {
                                                    phi_5401_ = (_e3301_ == 0u);
                                                }
                                                let _e3305_ = phi_5401_;
                                                let _e3309_ = buf_r[0];
                                                let _e3310_ = bitcast<u32>(_e3309_);
                                                let _e3311_ = (_e3310_ & 2139095040u);
                                                if (_e3311_ == 2139095040u) {
                                                    phi_5419_ = true;
                                                } else {
                                                    phi_5419_ = (_e3311_ == 0u);
                                                }
                                                let _e3315_ = phi_5419_;
                                                workgroupBarrier();
                                                let _e3320_ = bitcast<u32>(_e3247_[0].z);
                                                let _e3321_ = (_e3320_ & 2139095040u);
                                                if (_e3321_ == 2139095040u) {
                                                    phi_5438_ = true;
                                                } else {
                                                    phi_5438_ = (_e3321_ == 0u);
                                                }
                                                let _e3325_ = phi_5438_;
                                                let _e3328_ = bitcast<u32>(_e3247_[0].w);
                                                let _e3329_ = (_e3328_ & 2139095040u);
                                                if (_e3329_ == 2139095040u) {
                                                    phi_5454_ = true;
                                                } else {
                                                    phi_5454_ = (_e3329_ == 0u);
                                                }
                                                let _e3333_ = phi_5454_;
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3257_] = bitcast<f32>(select(_e3320_, 0u, _e3325_));
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3257_] = bitcast<f32>(select(_e3328_, 0u, _e3333_));
                                                workgroupBarrier();
                                                phi_5473_ = 128u;
                                                loop {
                                                    let _e3337_ = phi_5473_;
                                                    let _e3338_ = (_e3337_ > 0u);
                                                    if _e3338_ {
                                                        if (_e3257_ < _e3337_) {
                                                            let _e3340_ = (_e3257_ + _e3337_);
                                                            let _e3341_ = (_e3340_ < 320u);
                                                            if _e3341_ {
                                                            } else {
                                                                phi_11458_ = true;
                                                                break;
                                                            }
                                                            let _e3343_ = buf_l[_e3340_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11458_ = true;
                                                                break;
                                                            }
                                                            let _e3344_ = buf_l[_e3257_];
                                                            buf_l[_e3257_] = (_e3344_ + _e3343_);
                                                            if _e3341_ {
                                                            } else {
                                                                phi_11458_ = true;
                                                                break;
                                                            }
                                                            let _e3347_ = buf_r[_e3340_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11458_ = true;
                                                                break;
                                                            }
                                                            let _e3348_ = buf_r[_e3257_];
                                                            buf_r[_e3257_] = (_e3348_ + _e3347_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_5474_ = (_e3337_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_5474_ = u32();
                                                    }
                                                    let _e3353_ = phi_5474_;
                                                    phi_5473_ = _e3353_;
                                                    phi_11458_ = _e3297_;
                                                    if !(_e3338_) {
                                                        break;
                                                    }
                                                }
                                                let _e3356_ = phi_11458_;
                                                if _e3356_ {
                                                    break;
                                                }
                                                let _e3357_ = buf_l[0];
                                                let _e3358_ = bitcast<u32>(_e3357_);
                                                let _e3359_ = (_e3358_ & 2139095040u);
                                                if (_e3359_ == 2139095040u) {
                                                    phi_5534_ = true;
                                                } else {
                                                    phi_5534_ = (_e3359_ == 0u);
                                                }
                                                let _e3363_ = phi_5534_;
                                                let _e3366_ = buf_r[0];
                                                let _e3367_ = bitcast<u32>(_e3366_);
                                                let _e3368_ = (_e3367_ & 2139095040u);
                                                if (_e3368_ == 2139095040u) {
                                                    phi_5552_ = true;
                                                } else {
                                                    phi_5552_ = (_e3368_ == 0u);
                                                }
                                                let _e3372_ = phi_5552_;
                                                workgroupBarrier();
                                                let _e3375_ = (_e140_ == 0u);
                                                if _e3375_ {
                                                    let _e3377_ = (_e3253_ < _e138_);
                                                    if _e3377_ {
                                                        if _e3377_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e3253_] = vec4<f32>(bitcast<f32>(select(_e3300_, 0u, _e3305_)), bitcast<f32>(select(_e3310_, 0u, _e3315_)), bitcast<f32>(select(_e3358_, 0u, _e3363_)), bitcast<f32>(select(_e3367_, 0u, _e3372_)));
                                                    }
                                                }
                                                let _e3381_ = (_e3253_ + 1u);
                                                let _e3384_ = bitcast<u32>(_e3247_[1].x);
                                                let _e3385_ = (_e3384_ & 2139095040u);
                                                if (_e3385_ == 2139095040u) {
                                                    phi_5588_ = true;
                                                } else {
                                                    phi_5588_ = (_e3385_ == 0u);
                                                }
                                                let _e3389_ = phi_5588_;
                                                let _e3392_ = bitcast<u32>(_e3247_[1].y);
                                                let _e3393_ = (_e3392_ & 2139095040u);
                                                if (_e3393_ == 2139095040u) {
                                                    phi_5604_ = true;
                                                } else {
                                                    phi_5604_ = (_e3393_ == 0u);
                                                }
                                                let _e3397_ = phi_5604_;
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3257_] = bitcast<f32>(select(_e3384_, 0u, _e3389_));
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3257_] = bitcast<f32>(select(_e3392_, 0u, _e3397_));
                                                workgroupBarrier();
                                                phi_5623_ = 128u;
                                                loop {
                                                    let _e3401_ = phi_5623_;
                                                    let _e3402_ = (_e3401_ > 0u);
                                                    if _e3402_ {
                                                        if (_e3257_ < _e3401_) {
                                                            let _e3404_ = (_e3257_ + _e3401_);
                                                            let _e3405_ = (_e3404_ < 320u);
                                                            if _e3405_ {
                                                            } else {
                                                                phi_11470_ = true;
                                                                break;
                                                            }
                                                            let _e3407_ = buf_l[_e3404_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11470_ = true;
                                                                break;
                                                            }
                                                            let _e3408_ = buf_l[_e3257_];
                                                            buf_l[_e3257_] = (_e3408_ + _e3407_);
                                                            if _e3405_ {
                                                            } else {
                                                                phi_11470_ = true;
                                                                break;
                                                            }
                                                            let _e3411_ = buf_r[_e3404_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11470_ = true;
                                                                break;
                                                            }
                                                            let _e3412_ = buf_r[_e3257_];
                                                            buf_r[_e3257_] = (_e3412_ + _e3411_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_5624_ = (_e3401_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_5624_ = u32();
                                                    }
                                                    let _e3417_ = phi_5624_;
                                                    phi_5623_ = _e3417_;
                                                    phi_11470_ = _e3356_;
                                                    if !(_e3402_) {
                                                        break;
                                                    }
                                                }
                                                let _e3420_ = phi_11470_;
                                                if _e3420_ {
                                                    break;
                                                }
                                                let _e3421_ = buf_l[0];
                                                let _e3422_ = bitcast<u32>(_e3421_);
                                                let _e3423_ = (_e3422_ & 2139095040u);
                                                if (_e3423_ == 2139095040u) {
                                                    phi_5684_ = true;
                                                } else {
                                                    phi_5684_ = (_e3423_ == 0u);
                                                }
                                                let _e3427_ = phi_5684_;
                                                let _e3430_ = buf_r[0];
                                                let _e3431_ = bitcast<u32>(_e3430_);
                                                let _e3432_ = (_e3431_ & 2139095040u);
                                                if (_e3432_ == 2139095040u) {
                                                    phi_5702_ = true;
                                                } else {
                                                    phi_5702_ = (_e3432_ == 0u);
                                                }
                                                let _e3436_ = phi_5702_;
                                                workgroupBarrier();
                                                let _e3441_ = bitcast<u32>(_e3247_[1].z);
                                                let _e3442_ = (_e3441_ & 2139095040u);
                                                if (_e3442_ == 2139095040u) {
                                                    phi_5721_ = true;
                                                } else {
                                                    phi_5721_ = (_e3442_ == 0u);
                                                }
                                                let _e3446_ = phi_5721_;
                                                let _e3449_ = bitcast<u32>(_e3247_[1].w);
                                                let _e3450_ = (_e3449_ & 2139095040u);
                                                if (_e3450_ == 2139095040u) {
                                                    phi_5737_ = true;
                                                } else {
                                                    phi_5737_ = (_e3450_ == 0u);
                                                }
                                                let _e3454_ = phi_5737_;
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3257_] = bitcast<f32>(select(_e3441_, 0u, _e3446_));
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3257_] = bitcast<f32>(select(_e3449_, 0u, _e3454_));
                                                workgroupBarrier();
                                                phi_5756_ = 128u;
                                                loop {
                                                    let _e3458_ = phi_5756_;
                                                    let _e3459_ = (_e3458_ > 0u);
                                                    if _e3459_ {
                                                        if (_e3257_ < _e3458_) {
                                                            let _e3461_ = (_e3257_ + _e3458_);
                                                            let _e3462_ = (_e3461_ < 320u);
                                                            if _e3462_ {
                                                            } else {
                                                                phi_11484_ = true;
                                                                break;
                                                            }
                                                            let _e3464_ = buf_l[_e3461_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11484_ = true;
                                                                break;
                                                            }
                                                            let _e3465_ = buf_l[_e3257_];
                                                            buf_l[_e3257_] = (_e3465_ + _e3464_);
                                                            if _e3462_ {
                                                            } else {
                                                                phi_11484_ = true;
                                                                break;
                                                            }
                                                            let _e3468_ = buf_r[_e3461_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11484_ = true;
                                                                break;
                                                            }
                                                            let _e3469_ = buf_r[_e3257_];
                                                            buf_r[_e3257_] = (_e3469_ + _e3468_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_5757_ = (_e3458_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_5757_ = u32();
                                                    }
                                                    let _e3474_ = phi_5757_;
                                                    phi_5756_ = _e3474_;
                                                    phi_11484_ = _e3420_;
                                                    if !(_e3459_) {
                                                        break;
                                                    }
                                                }
                                                let _e3477_ = phi_11484_;
                                                if _e3477_ {
                                                    break;
                                                }
                                                let _e3478_ = buf_l[0];
                                                let _e3479_ = bitcast<u32>(_e3478_);
                                                let _e3480_ = (_e3479_ & 2139095040u);
                                                if (_e3480_ == 2139095040u) {
                                                    phi_5817_ = true;
                                                } else {
                                                    phi_5817_ = (_e3480_ == 0u);
                                                }
                                                let _e3484_ = phi_5817_;
                                                let _e3487_ = buf_r[0];
                                                let _e3488_ = bitcast<u32>(_e3487_);
                                                let _e3489_ = (_e3488_ & 2139095040u);
                                                if (_e3489_ == 2139095040u) {
                                                    phi_5835_ = true;
                                                } else {
                                                    phi_5835_ = (_e3489_ == 0u);
                                                }
                                                let _e3493_ = phi_5835_;
                                                workgroupBarrier();
                                                if _e3375_ {
                                                    let _e3497_ = (_e3381_ < _e138_);
                                                    if _e3497_ {
                                                        if _e3497_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e3381_] = vec4<f32>(bitcast<f32>(select(_e3422_, 0u, _e3427_)), bitcast<f32>(select(_e3431_, 0u, _e3436_)), bitcast<f32>(select(_e3479_, 0u, _e3484_)), bitcast<f32>(select(_e3488_, 0u, _e3493_)));
                                                    }
                                                }
                                                let _e3501_ = (_e3253_ + 2u);
                                                let _e3504_ = bitcast<u32>(_e3247_[2].x);
                                                let _e3505_ = (_e3504_ & 2139095040u);
                                                if (_e3505_ == 2139095040u) {
                                                    phi_5871_ = true;
                                                } else {
                                                    phi_5871_ = (_e3505_ == 0u);
                                                }
                                                let _e3509_ = phi_5871_;
                                                let _e3512_ = bitcast<u32>(_e3247_[2].y);
                                                let _e3513_ = (_e3512_ & 2139095040u);
                                                if (_e3513_ == 2139095040u) {
                                                    phi_5887_ = true;
                                                } else {
                                                    phi_5887_ = (_e3513_ == 0u);
                                                }
                                                let _e3517_ = phi_5887_;
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3257_] = bitcast<f32>(select(_e3504_, 0u, _e3509_));
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3257_] = bitcast<f32>(select(_e3512_, 0u, _e3517_));
                                                workgroupBarrier();
                                                phi_5906_ = 128u;
                                                loop {
                                                    let _e3521_ = phi_5906_;
                                                    let _e3522_ = (_e3521_ > 0u);
                                                    if _e3522_ {
                                                        if (_e3257_ < _e3521_) {
                                                            let _e3524_ = (_e3257_ + _e3521_);
                                                            let _e3525_ = (_e3524_ < 320u);
                                                            if _e3525_ {
                                                            } else {
                                                                phi_11496_ = true;
                                                                break;
                                                            }
                                                            let _e3527_ = buf_l[_e3524_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11496_ = true;
                                                                break;
                                                            }
                                                            let _e3528_ = buf_l[_e3257_];
                                                            buf_l[_e3257_] = (_e3528_ + _e3527_);
                                                            if _e3525_ {
                                                            } else {
                                                                phi_11496_ = true;
                                                                break;
                                                            }
                                                            let _e3531_ = buf_r[_e3524_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11496_ = true;
                                                                break;
                                                            }
                                                            let _e3532_ = buf_r[_e3257_];
                                                            buf_r[_e3257_] = (_e3532_ + _e3531_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_5907_ = (_e3521_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_5907_ = u32();
                                                    }
                                                    let _e3537_ = phi_5907_;
                                                    phi_5906_ = _e3537_;
                                                    phi_11496_ = _e3477_;
                                                    if !(_e3522_) {
                                                        break;
                                                    }
                                                }
                                                let _e3540_ = phi_11496_;
                                                if _e3540_ {
                                                    break;
                                                }
                                                let _e3541_ = buf_l[0];
                                                let _e3542_ = bitcast<u32>(_e3541_);
                                                let _e3543_ = (_e3542_ & 2139095040u);
                                                if (_e3543_ == 2139095040u) {
                                                    phi_5967_ = true;
                                                } else {
                                                    phi_5967_ = (_e3543_ == 0u);
                                                }
                                                let _e3547_ = phi_5967_;
                                                let _e3550_ = buf_r[0];
                                                let _e3551_ = bitcast<u32>(_e3550_);
                                                let _e3552_ = (_e3551_ & 2139095040u);
                                                if (_e3552_ == 2139095040u) {
                                                    phi_5985_ = true;
                                                } else {
                                                    phi_5985_ = (_e3552_ == 0u);
                                                }
                                                let _e3556_ = phi_5985_;
                                                workgroupBarrier();
                                                let _e3561_ = bitcast<u32>(_e3247_[2].z);
                                                let _e3562_ = (_e3561_ & 2139095040u);
                                                if (_e3562_ == 2139095040u) {
                                                    phi_6004_ = true;
                                                } else {
                                                    phi_6004_ = (_e3562_ == 0u);
                                                }
                                                let _e3566_ = phi_6004_;
                                                let _e3569_ = bitcast<u32>(_e3247_[2].w);
                                                let _e3570_ = (_e3569_ & 2139095040u);
                                                if (_e3570_ == 2139095040u) {
                                                    phi_6020_ = true;
                                                } else {
                                                    phi_6020_ = (_e3570_ == 0u);
                                                }
                                                let _e3574_ = phi_6020_;
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3257_] = bitcast<f32>(select(_e3561_, 0u, _e3566_));
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3257_] = bitcast<f32>(select(_e3569_, 0u, _e3574_));
                                                workgroupBarrier();
                                                phi_6039_ = 128u;
                                                loop {
                                                    let _e3578_ = phi_6039_;
                                                    let _e3579_ = (_e3578_ > 0u);
                                                    if _e3579_ {
                                                        if (_e3257_ < _e3578_) {
                                                            let _e3581_ = (_e3257_ + _e3578_);
                                                            let _e3582_ = (_e3581_ < 320u);
                                                            if _e3582_ {
                                                            } else {
                                                                phi_11510_ = true;
                                                                break;
                                                            }
                                                            let _e3584_ = buf_l[_e3581_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11510_ = true;
                                                                break;
                                                            }
                                                            let _e3585_ = buf_l[_e3257_];
                                                            buf_l[_e3257_] = (_e3585_ + _e3584_);
                                                            if _e3582_ {
                                                            } else {
                                                                phi_11510_ = true;
                                                                break;
                                                            }
                                                            let _e3588_ = buf_r[_e3581_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11510_ = true;
                                                                break;
                                                            }
                                                            let _e3589_ = buf_r[_e3257_];
                                                            buf_r[_e3257_] = (_e3589_ + _e3588_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6040_ = (_e3578_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6040_ = u32();
                                                    }
                                                    let _e3594_ = phi_6040_;
                                                    phi_6039_ = _e3594_;
                                                    phi_11510_ = _e3540_;
                                                    if !(_e3579_) {
                                                        break;
                                                    }
                                                }
                                                let _e3597_ = phi_11510_;
                                                if _e3597_ {
                                                    break;
                                                }
                                                let _e3598_ = buf_l[0];
                                                let _e3599_ = bitcast<u32>(_e3598_);
                                                let _e3600_ = (_e3599_ & 2139095040u);
                                                if (_e3600_ == 2139095040u) {
                                                    phi_6100_ = true;
                                                } else {
                                                    phi_6100_ = (_e3600_ == 0u);
                                                }
                                                let _e3604_ = phi_6100_;
                                                let _e3607_ = buf_r[0];
                                                let _e3608_ = bitcast<u32>(_e3607_);
                                                let _e3609_ = (_e3608_ & 2139095040u);
                                                if (_e3609_ == 2139095040u) {
                                                    phi_6118_ = true;
                                                } else {
                                                    phi_6118_ = (_e3609_ == 0u);
                                                }
                                                let _e3613_ = phi_6118_;
                                                workgroupBarrier();
                                                if _e3375_ {
                                                    let _e3617_ = (_e3501_ < _e138_);
                                                    if _e3617_ {
                                                        if _e3617_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e3501_] = vec4<f32>(bitcast<f32>(select(_e3542_, 0u, _e3547_)), bitcast<f32>(select(_e3551_, 0u, _e3556_)), bitcast<f32>(select(_e3599_, 0u, _e3604_)), bitcast<f32>(select(_e3608_, 0u, _e3613_)));
                                                    }
                                                }
                                                let _e3621_ = (_e3253_ + 3u);
                                                let _e3624_ = bitcast<u32>(_e3245_[0].x);
                                                let _e3625_ = (_e3624_ & 2139095040u);
                                                if (_e3625_ == 2139095040u) {
                                                    phi_6154_ = true;
                                                } else {
                                                    phi_6154_ = (_e3625_ == 0u);
                                                }
                                                let _e3629_ = phi_6154_;
                                                let _e3632_ = bitcast<u32>(_e3245_[0].y);
                                                let _e3633_ = (_e3632_ & 2139095040u);
                                                if (_e3633_ == 2139095040u) {
                                                    phi_6170_ = true;
                                                } else {
                                                    phi_6170_ = (_e3633_ == 0u);
                                                }
                                                let _e3637_ = phi_6170_;
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3257_] = bitcast<f32>(select(_e3624_, 0u, _e3629_));
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3257_] = bitcast<f32>(select(_e3632_, 0u, _e3637_));
                                                workgroupBarrier();
                                                phi_6189_ = 128u;
                                                loop {
                                                    let _e3641_ = phi_6189_;
                                                    let _e3642_ = (_e3641_ > 0u);
                                                    if _e3642_ {
                                                        if (_e3257_ < _e3641_) {
                                                            let _e3644_ = (_e3257_ + _e3641_);
                                                            let _e3645_ = (_e3644_ < 320u);
                                                            if _e3645_ {
                                                            } else {
                                                                phi_11522_ = true;
                                                                break;
                                                            }
                                                            let _e3647_ = buf_l[_e3644_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11522_ = true;
                                                                break;
                                                            }
                                                            let _e3648_ = buf_l[_e3257_];
                                                            buf_l[_e3257_] = (_e3648_ + _e3647_);
                                                            if _e3645_ {
                                                            } else {
                                                                phi_11522_ = true;
                                                                break;
                                                            }
                                                            let _e3651_ = buf_r[_e3644_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11522_ = true;
                                                                break;
                                                            }
                                                            let _e3652_ = buf_r[_e3257_];
                                                            buf_r[_e3257_] = (_e3652_ + _e3651_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6190_ = (_e3641_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6190_ = u32();
                                                    }
                                                    let _e3657_ = phi_6190_;
                                                    phi_6189_ = _e3657_;
                                                    phi_11522_ = _e3597_;
                                                    if !(_e3642_) {
                                                        break;
                                                    }
                                                }
                                                let _e3660_ = phi_11522_;
                                                if _e3660_ {
                                                    break;
                                                }
                                                let _e3661_ = buf_l[0];
                                                let _e3662_ = bitcast<u32>(_e3661_);
                                                let _e3663_ = (_e3662_ & 2139095040u);
                                                if (_e3663_ == 2139095040u) {
                                                    phi_6250_ = true;
                                                } else {
                                                    phi_6250_ = (_e3663_ == 0u);
                                                }
                                                let _e3667_ = phi_6250_;
                                                let _e3670_ = buf_r[0];
                                                let _e3671_ = bitcast<u32>(_e3670_);
                                                let _e3672_ = (_e3671_ & 2139095040u);
                                                if (_e3672_ == 2139095040u) {
                                                    phi_6268_ = true;
                                                } else {
                                                    phi_6268_ = (_e3672_ == 0u);
                                                }
                                                let _e3676_ = phi_6268_;
                                                workgroupBarrier();
                                                let _e3681_ = bitcast<u32>(_e3245_[0].z);
                                                let _e3682_ = (_e3681_ & 2139095040u);
                                                if (_e3682_ == 2139095040u) {
                                                    phi_6287_ = true;
                                                } else {
                                                    phi_6287_ = (_e3682_ == 0u);
                                                }
                                                let _e3686_ = phi_6287_;
                                                let _e3689_ = bitcast<u32>(_e3245_[0].w);
                                                let _e3690_ = (_e3689_ & 2139095040u);
                                                if (_e3690_ == 2139095040u) {
                                                    phi_6303_ = true;
                                                } else {
                                                    phi_6303_ = (_e3690_ == 0u);
                                                }
                                                let _e3694_ = phi_6303_;
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3257_] = bitcast<f32>(select(_e3681_, 0u, _e3686_));
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3257_] = bitcast<f32>(select(_e3689_, 0u, _e3694_));
                                                workgroupBarrier();
                                                phi_6322_ = 128u;
                                                loop {
                                                    let _e3698_ = phi_6322_;
                                                    let _e3699_ = (_e3698_ > 0u);
                                                    if _e3699_ {
                                                        if (_e3257_ < _e3698_) {
                                                            let _e3701_ = (_e3257_ + _e3698_);
                                                            let _e3702_ = (_e3701_ < 320u);
                                                            if _e3702_ {
                                                            } else {
                                                                phi_11536_ = true;
                                                                break;
                                                            }
                                                            let _e3704_ = buf_l[_e3701_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11536_ = true;
                                                                break;
                                                            }
                                                            let _e3705_ = buf_l[_e3257_];
                                                            buf_l[_e3257_] = (_e3705_ + _e3704_);
                                                            if _e3702_ {
                                                            } else {
                                                                phi_11536_ = true;
                                                                break;
                                                            }
                                                            let _e3708_ = buf_r[_e3701_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11536_ = true;
                                                                break;
                                                            }
                                                            let _e3709_ = buf_r[_e3257_];
                                                            buf_r[_e3257_] = (_e3709_ + _e3708_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6323_ = (_e3698_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6323_ = u32();
                                                    }
                                                    let _e3714_ = phi_6323_;
                                                    phi_6322_ = _e3714_;
                                                    phi_11536_ = _e3660_;
                                                    if !(_e3699_) {
                                                        break;
                                                    }
                                                }
                                                let _e3717_ = phi_11536_;
                                                if _e3717_ {
                                                    break;
                                                }
                                                let _e3718_ = buf_l[0];
                                                let _e3719_ = bitcast<u32>(_e3718_);
                                                let _e3720_ = (_e3719_ & 2139095040u);
                                                if (_e3720_ == 2139095040u) {
                                                    phi_6383_ = true;
                                                } else {
                                                    phi_6383_ = (_e3720_ == 0u);
                                                }
                                                let _e3724_ = phi_6383_;
                                                let _e3727_ = buf_r[0];
                                                let _e3728_ = bitcast<u32>(_e3727_);
                                                let _e3729_ = (_e3728_ & 2139095040u);
                                                if (_e3729_ == 2139095040u) {
                                                    phi_6401_ = true;
                                                } else {
                                                    phi_6401_ = (_e3729_ == 0u);
                                                }
                                                let _e3733_ = phi_6401_;
                                                workgroupBarrier();
                                                if _e3375_ {
                                                    let _e3737_ = (_e3621_ < _e138_);
                                                    if _e3737_ {
                                                        if _e3737_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e3621_] = vec4<f32>(bitcast<f32>(select(_e3662_, 0u, _e3667_)), bitcast<f32>(select(_e3671_, 0u, _e3676_)), bitcast<f32>(select(_e3719_, 0u, _e3724_)), bitcast<f32>(select(_e3728_, 0u, _e3733_)));
                                                    }
                                                }
                                                let _e3741_ = (_e3253_ + 4u);
                                                let _e3744_ = bitcast<u32>(_e3245_[1].x);
                                                let _e3745_ = (_e3744_ & 2139095040u);
                                                if (_e3745_ == 2139095040u) {
                                                    phi_6437_ = true;
                                                } else {
                                                    phi_6437_ = (_e3745_ == 0u);
                                                }
                                                let _e3749_ = phi_6437_;
                                                let _e3752_ = bitcast<u32>(_e3245_[1].y);
                                                let _e3753_ = (_e3752_ & 2139095040u);
                                                if (_e3753_ == 2139095040u) {
                                                    phi_6453_ = true;
                                                } else {
                                                    phi_6453_ = (_e3753_ == 0u);
                                                }
                                                let _e3757_ = phi_6453_;
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3257_] = bitcast<f32>(select(_e3744_, 0u, _e3749_));
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3257_] = bitcast<f32>(select(_e3752_, 0u, _e3757_));
                                                workgroupBarrier();
                                                phi_6472_ = 128u;
                                                loop {
                                                    let _e3761_ = phi_6472_;
                                                    let _e3762_ = (_e3761_ > 0u);
                                                    if _e3762_ {
                                                        if (_e3257_ < _e3761_) {
                                                            let _e3764_ = (_e3257_ + _e3761_);
                                                            let _e3765_ = (_e3764_ < 320u);
                                                            if _e3765_ {
                                                            } else {
                                                                phi_11548_ = true;
                                                                break;
                                                            }
                                                            let _e3767_ = buf_l[_e3764_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11548_ = true;
                                                                break;
                                                            }
                                                            let _e3768_ = buf_l[_e3257_];
                                                            buf_l[_e3257_] = (_e3768_ + _e3767_);
                                                            if _e3765_ {
                                                            } else {
                                                                phi_11548_ = true;
                                                                break;
                                                            }
                                                            let _e3771_ = buf_r[_e3764_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11548_ = true;
                                                                break;
                                                            }
                                                            let _e3772_ = buf_r[_e3257_];
                                                            buf_r[_e3257_] = (_e3772_ + _e3771_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6473_ = (_e3761_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6473_ = u32();
                                                    }
                                                    let _e3777_ = phi_6473_;
                                                    phi_6472_ = _e3777_;
                                                    phi_11548_ = _e3717_;
                                                    if !(_e3762_) {
                                                        break;
                                                    }
                                                }
                                                let _e3780_ = phi_11548_;
                                                if _e3780_ {
                                                    break;
                                                }
                                                let _e3781_ = buf_l[0];
                                                let _e3782_ = bitcast<u32>(_e3781_);
                                                let _e3783_ = (_e3782_ & 2139095040u);
                                                if (_e3783_ == 2139095040u) {
                                                    phi_6533_ = true;
                                                } else {
                                                    phi_6533_ = (_e3783_ == 0u);
                                                }
                                                let _e3787_ = phi_6533_;
                                                let _e3790_ = buf_r[0];
                                                let _e3791_ = bitcast<u32>(_e3790_);
                                                let _e3792_ = (_e3791_ & 2139095040u);
                                                if (_e3792_ == 2139095040u) {
                                                    phi_6551_ = true;
                                                } else {
                                                    phi_6551_ = (_e3792_ == 0u);
                                                }
                                                let _e3796_ = phi_6551_;
                                                workgroupBarrier();
                                                let _e3801_ = bitcast<u32>(_e3245_[1].z);
                                                let _e3802_ = (_e3801_ & 2139095040u);
                                                if (_e3802_ == 2139095040u) {
                                                    phi_6570_ = true;
                                                } else {
                                                    phi_6570_ = (_e3802_ == 0u);
                                                }
                                                let _e3806_ = phi_6570_;
                                                let _e3809_ = bitcast<u32>(_e3245_[1].w);
                                                let _e3810_ = (_e3809_ & 2139095040u);
                                                if (_e3810_ == 2139095040u) {
                                                    phi_6586_ = true;
                                                } else {
                                                    phi_6586_ = (_e3810_ == 0u);
                                                }
                                                let _e3814_ = phi_6586_;
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3257_] = bitcast<f32>(select(_e3801_, 0u, _e3806_));
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3257_] = bitcast<f32>(select(_e3809_, 0u, _e3814_));
                                                workgroupBarrier();
                                                phi_6605_ = 128u;
                                                loop {
                                                    let _e3818_ = phi_6605_;
                                                    let _e3819_ = (_e3818_ > 0u);
                                                    if _e3819_ {
                                                        if (_e3257_ < _e3818_) {
                                                            let _e3821_ = (_e3257_ + _e3818_);
                                                            let _e3822_ = (_e3821_ < 320u);
                                                            if _e3822_ {
                                                            } else {
                                                                phi_11562_ = true;
                                                                break;
                                                            }
                                                            let _e3824_ = buf_l[_e3821_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11562_ = true;
                                                                break;
                                                            }
                                                            let _e3825_ = buf_l[_e3257_];
                                                            buf_l[_e3257_] = (_e3825_ + _e3824_);
                                                            if _e3822_ {
                                                            } else {
                                                                phi_11562_ = true;
                                                                break;
                                                            }
                                                            let _e3828_ = buf_r[_e3821_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11562_ = true;
                                                                break;
                                                            }
                                                            let _e3829_ = buf_r[_e3257_];
                                                            buf_r[_e3257_] = (_e3829_ + _e3828_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6606_ = (_e3818_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6606_ = u32();
                                                    }
                                                    let _e3834_ = phi_6606_;
                                                    phi_6605_ = _e3834_;
                                                    phi_11562_ = _e3780_;
                                                    if !(_e3819_) {
                                                        break;
                                                    }
                                                }
                                                let _e3837_ = phi_11562_;
                                                if _e3837_ {
                                                    break;
                                                }
                                                let _e3838_ = buf_l[0];
                                                let _e3839_ = bitcast<u32>(_e3838_);
                                                let _e3840_ = (_e3839_ & 2139095040u);
                                                if (_e3840_ == 2139095040u) {
                                                    phi_6666_ = true;
                                                } else {
                                                    phi_6666_ = (_e3840_ == 0u);
                                                }
                                                let _e3844_ = phi_6666_;
                                                let _e3847_ = buf_r[0];
                                                let _e3848_ = bitcast<u32>(_e3847_);
                                                let _e3849_ = (_e3848_ & 2139095040u);
                                                if (_e3849_ == 2139095040u) {
                                                    phi_6684_ = true;
                                                } else {
                                                    phi_6684_ = (_e3849_ == 0u);
                                                }
                                                let _e3853_ = phi_6684_;
                                                workgroupBarrier();
                                                if _e3375_ {
                                                    let _e3857_ = (_e3741_ < _e138_);
                                                    if _e3857_ {
                                                        if _e3857_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e3741_] = vec4<f32>(bitcast<f32>(select(_e3782_, 0u, _e3787_)), bitcast<f32>(select(_e3791_, 0u, _e3796_)), bitcast<f32>(select(_e3839_, 0u, _e3844_)), bitcast<f32>(select(_e3848_, 0u, _e3853_)));
                                                    }
                                                }
                                                let _e3861_ = (_e3253_ + 5u);
                                                let _e3864_ = bitcast<u32>(_e3245_[2].x);
                                                let _e3865_ = (_e3864_ & 2139095040u);
                                                if (_e3865_ == 2139095040u) {
                                                    phi_6720_ = true;
                                                } else {
                                                    phi_6720_ = (_e3865_ == 0u);
                                                }
                                                let _e3869_ = phi_6720_;
                                                let _e3872_ = bitcast<u32>(_e3245_[2].y);
                                                let _e3873_ = (_e3872_ & 2139095040u);
                                                if (_e3873_ == 2139095040u) {
                                                    phi_6736_ = true;
                                                } else {
                                                    phi_6736_ = (_e3873_ == 0u);
                                                }
                                                let _e3877_ = phi_6736_;
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3257_] = bitcast<f32>(select(_e3864_, 0u, _e3869_));
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3257_] = bitcast<f32>(select(_e3872_, 0u, _e3877_));
                                                workgroupBarrier();
                                                phi_6755_ = 128u;
                                                loop {
                                                    let _e3881_ = phi_6755_;
                                                    let _e3882_ = (_e3881_ > 0u);
                                                    if _e3882_ {
                                                        if (_e3257_ < _e3881_) {
                                                            let _e3884_ = (_e3257_ + _e3881_);
                                                            let _e3885_ = (_e3884_ < 320u);
                                                            if _e3885_ {
                                                            } else {
                                                                phi_11574_ = true;
                                                                break;
                                                            }
                                                            let _e3887_ = buf_l[_e3884_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11574_ = true;
                                                                break;
                                                            }
                                                            let _e3888_ = buf_l[_e3257_];
                                                            buf_l[_e3257_] = (_e3888_ + _e3887_);
                                                            if _e3885_ {
                                                            } else {
                                                                phi_11574_ = true;
                                                                break;
                                                            }
                                                            let _e3891_ = buf_r[_e3884_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11574_ = true;
                                                                break;
                                                            }
                                                            let _e3892_ = buf_r[_e3257_];
                                                            buf_r[_e3257_] = (_e3892_ + _e3891_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6756_ = (_e3881_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6756_ = u32();
                                                    }
                                                    let _e3897_ = phi_6756_;
                                                    phi_6755_ = _e3897_;
                                                    phi_11574_ = _e3837_;
                                                    if !(_e3882_) {
                                                        break;
                                                    }
                                                }
                                                let _e3900_ = phi_11574_;
                                                if _e3900_ {
                                                    break;
                                                }
                                                let _e3901_ = buf_l[0];
                                                let _e3902_ = bitcast<u32>(_e3901_);
                                                let _e3903_ = (_e3902_ & 2139095040u);
                                                if (_e3903_ == 2139095040u) {
                                                    phi_6816_ = true;
                                                } else {
                                                    phi_6816_ = (_e3903_ == 0u);
                                                }
                                                let _e3907_ = phi_6816_;
                                                let _e3910_ = buf_r[0];
                                                let _e3911_ = bitcast<u32>(_e3910_);
                                                let _e3912_ = (_e3911_ & 2139095040u);
                                                if (_e3912_ == 2139095040u) {
                                                    phi_6834_ = true;
                                                } else {
                                                    phi_6834_ = (_e3912_ == 0u);
                                                }
                                                let _e3916_ = phi_6834_;
                                                workgroupBarrier();
                                                let _e3921_ = bitcast<u32>(_e3245_[2].z);
                                                let _e3922_ = (_e3921_ & 2139095040u);
                                                if (_e3922_ == 2139095040u) {
                                                    phi_6853_ = true;
                                                } else {
                                                    phi_6853_ = (_e3922_ == 0u);
                                                }
                                                let _e3926_ = phi_6853_;
                                                let _e3929_ = bitcast<u32>(_e3245_[2].w);
                                                let _e3930_ = (_e3929_ & 2139095040u);
                                                if (_e3930_ == 2139095040u) {
                                                    phi_6869_ = true;
                                                } else {
                                                    phi_6869_ = (_e3930_ == 0u);
                                                }
                                                let _e3934_ = phi_6869_;
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3257_] = bitcast<f32>(select(_e3921_, 0u, _e3926_));
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3257_] = bitcast<f32>(select(_e3929_, 0u, _e3934_));
                                                workgroupBarrier();
                                                phi_6888_ = 128u;
                                                loop {
                                                    let _e3938_ = phi_6888_;
                                                    let _e3939_ = (_e3938_ > 0u);
                                                    if _e3939_ {
                                                        if (_e3257_ < _e3938_) {
                                                            let _e3941_ = (_e3257_ + _e3938_);
                                                            let _e3942_ = (_e3941_ < 320u);
                                                            if _e3942_ {
                                                            } else {
                                                                phi_11588_ = true;
                                                                break;
                                                            }
                                                            let _e3944_ = buf_l[_e3941_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11588_ = true;
                                                                break;
                                                            }
                                                            let _e3945_ = buf_l[_e3257_];
                                                            buf_l[_e3257_] = (_e3945_ + _e3944_);
                                                            if _e3942_ {
                                                            } else {
                                                                phi_11588_ = true;
                                                                break;
                                                            }
                                                            let _e3948_ = buf_r[_e3941_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11588_ = true;
                                                                break;
                                                            }
                                                            let _e3949_ = buf_r[_e3257_];
                                                            buf_r[_e3257_] = (_e3949_ + _e3948_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6889_ = (_e3938_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6889_ = u32();
                                                    }
                                                    let _e3954_ = phi_6889_;
                                                    phi_6888_ = _e3954_;
                                                    phi_11588_ = _e3900_;
                                                    if !(_e3939_) {
                                                        break;
                                                    }
                                                }
                                                let _e3957_ = phi_11588_;
                                                if _e3957_ {
                                                    break;
                                                }
                                                let _e3958_ = buf_l[0];
                                                let _e3959_ = bitcast<u32>(_e3958_);
                                                let _e3960_ = (_e3959_ & 2139095040u);
                                                if (_e3960_ == 2139095040u) {
                                                    phi_6949_ = true;
                                                } else {
                                                    phi_6949_ = (_e3960_ == 0u);
                                                }
                                                let _e3964_ = phi_6949_;
                                                let _e3967_ = buf_r[0];
                                                let _e3968_ = bitcast<u32>(_e3967_);
                                                let _e3969_ = (_e3968_ & 2139095040u);
                                                if (_e3969_ == 2139095040u) {
                                                    phi_6967_ = true;
                                                } else {
                                                    phi_6967_ = (_e3969_ == 0u);
                                                }
                                                let _e3973_ = phi_6967_;
                                                workgroupBarrier();
                                                if _e3375_ {
                                                    let _e3977_ = (_e3861_ < _e138_);
                                                    if _e3977_ {
                                                        if _e3977_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e3861_] = vec4<f32>(bitcast<f32>(select(_e3902_, 0u, _e3907_)), bitcast<f32>(select(_e3911_, 0u, _e3916_)), bitcast<f32>(select(_e3959_, 0u, _e3964_)), bitcast<f32>(select(_e3968_, 0u, _e3973_)));
                                                    }
                                                }
                                                if _e1429_ {
                                                    phi_11764_ = _e3957_;
                                                } else {
                                                    let _e3981_ = (_e3253_ + 6u);
                                                    let _e3984_ = bitcast<u32>(_e3243_[0].x);
                                                    let _e3985_ = (_e3984_ & 2139095040u);
                                                    if (_e3985_ == 2139095040u) {
                                                        phi_7006_ = true;
                                                    } else {
                                                        phi_7006_ = (_e3985_ == 0u);
                                                    }
                                                    let _e3989_ = phi_7006_;
                                                    let _e3992_ = bitcast<u32>(_e3243_[0].y);
                                                    let _e3993_ = (_e3992_ & 2139095040u);
                                                    if (_e3993_ == 2139095040u) {
                                                        phi_7022_ = true;
                                                    } else {
                                                        phi_7022_ = (_e3993_ == 0u);
                                                    }
                                                    let _e3997_ = phi_7022_;
                                                    if _e3274_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3257_] = bitcast<f32>(select(_e3984_, 0u, _e3989_));
                                                    if _e3274_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3257_] = bitcast<f32>(select(_e3992_, 0u, _e3997_));
                                                    workgroupBarrier();
                                                    phi_7041_ = 128u;
                                                    loop {
                                                        let _e4001_ = phi_7041_;
                                                        let _e4002_ = (_e4001_ > 0u);
                                                        if _e4002_ {
                                                            if (_e3257_ < _e4001_) {
                                                                let _e4004_ = (_e3257_ + _e4001_);
                                                                let _e4005_ = (_e4004_ < 320u);
                                                                if _e4005_ {
                                                                } else {
                                                                    phi_11600_ = true;
                                                                    break;
                                                                }
                                                                let _e4007_ = buf_l[_e4004_];
                                                                if _e3274_ {
                                                                } else {
                                                                    phi_11600_ = true;
                                                                    break;
                                                                }
                                                                let _e4008_ = buf_l[_e3257_];
                                                                buf_l[_e3257_] = (_e4008_ + _e4007_);
                                                                if _e4005_ {
                                                                } else {
                                                                    phi_11600_ = true;
                                                                    break;
                                                                }
                                                                let _e4011_ = buf_r[_e4004_];
                                                                if _e3274_ {
                                                                } else {
                                                                    phi_11600_ = true;
                                                                    break;
                                                                }
                                                                let _e4012_ = buf_r[_e3257_];
                                                                buf_r[_e3257_] = (_e4012_ + _e4011_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7042_ = (_e4001_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7042_ = u32();
                                                        }
                                                        let _e4017_ = phi_7042_;
                                                        phi_7041_ = _e4017_;
                                                        phi_11600_ = _e3957_;
                                                        if !(_e4002_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4020_ = phi_11600_;
                                                    if _e4020_ {
                                                        break;
                                                    }
                                                    let _e4021_ = buf_l[0];
                                                    let _e4022_ = bitcast<u32>(_e4021_);
                                                    let _e4023_ = (_e4022_ & 2139095040u);
                                                    if (_e4023_ == 2139095040u) {
                                                        phi_7102_ = true;
                                                    } else {
                                                        phi_7102_ = (_e4023_ == 0u);
                                                    }
                                                    let _e4027_ = phi_7102_;
                                                    let _e4030_ = buf_r[0];
                                                    let _e4031_ = bitcast<u32>(_e4030_);
                                                    let _e4032_ = (_e4031_ & 2139095040u);
                                                    if (_e4032_ == 2139095040u) {
                                                        phi_7120_ = true;
                                                    } else {
                                                        phi_7120_ = (_e4032_ == 0u);
                                                    }
                                                    let _e4036_ = phi_7120_;
                                                    workgroupBarrier();
                                                    let _e4041_ = bitcast<u32>(_e3243_[0].z);
                                                    let _e4042_ = (_e4041_ & 2139095040u);
                                                    if (_e4042_ == 2139095040u) {
                                                        phi_7139_ = true;
                                                    } else {
                                                        phi_7139_ = (_e4042_ == 0u);
                                                    }
                                                    let _e4046_ = phi_7139_;
                                                    let _e4049_ = bitcast<u32>(_e3243_[0].w);
                                                    let _e4050_ = (_e4049_ & 2139095040u);
                                                    if (_e4050_ == 2139095040u) {
                                                        phi_7155_ = true;
                                                    } else {
                                                        phi_7155_ = (_e4050_ == 0u);
                                                    }
                                                    let _e4054_ = phi_7155_;
                                                    if _e3274_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3257_] = bitcast<f32>(select(_e4041_, 0u, _e4046_));
                                                    if _e3274_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3257_] = bitcast<f32>(select(_e4049_, 0u, _e4054_));
                                                    workgroupBarrier();
                                                    phi_7174_ = 128u;
                                                    loop {
                                                        let _e4058_ = phi_7174_;
                                                        let _e4059_ = (_e4058_ > 0u);
                                                        if _e4059_ {
                                                            if (_e3257_ < _e4058_) {
                                                                let _e4061_ = (_e3257_ + _e4058_);
                                                                let _e4062_ = (_e4061_ < 320u);
                                                                if _e4062_ {
                                                                } else {
                                                                    phi_11614_ = true;
                                                                    break;
                                                                }
                                                                let _e4064_ = buf_l[_e4061_];
                                                                if _e3274_ {
                                                                } else {
                                                                    phi_11614_ = true;
                                                                    break;
                                                                }
                                                                let _e4065_ = buf_l[_e3257_];
                                                                buf_l[_e3257_] = (_e4065_ + _e4064_);
                                                                if _e4062_ {
                                                                } else {
                                                                    phi_11614_ = true;
                                                                    break;
                                                                }
                                                                let _e4068_ = buf_r[_e4061_];
                                                                if _e3274_ {
                                                                } else {
                                                                    phi_11614_ = true;
                                                                    break;
                                                                }
                                                                let _e4069_ = buf_r[_e3257_];
                                                                buf_r[_e3257_] = (_e4069_ + _e4068_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7175_ = (_e4058_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7175_ = u32();
                                                        }
                                                        let _e4074_ = phi_7175_;
                                                        phi_7174_ = _e4074_;
                                                        phi_11614_ = _e4020_;
                                                        if !(_e4059_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4077_ = phi_11614_;
                                                    if _e4077_ {
                                                        break;
                                                    }
                                                    let _e4078_ = buf_l[0];
                                                    let _e4079_ = bitcast<u32>(_e4078_);
                                                    let _e4080_ = (_e4079_ & 2139095040u);
                                                    if (_e4080_ == 2139095040u) {
                                                        phi_7235_ = true;
                                                    } else {
                                                        phi_7235_ = (_e4080_ == 0u);
                                                    }
                                                    let _e4084_ = phi_7235_;
                                                    let _e4087_ = buf_r[0];
                                                    let _e4088_ = bitcast<u32>(_e4087_);
                                                    let _e4089_ = (_e4088_ & 2139095040u);
                                                    if (_e4089_ == 2139095040u) {
                                                        phi_7253_ = true;
                                                    } else {
                                                        phi_7253_ = (_e4089_ == 0u);
                                                    }
                                                    let _e4093_ = phi_7253_;
                                                    workgroupBarrier();
                                                    if _e3375_ {
                                                        let _e4097_ = (_e3981_ < _e138_);
                                                        if _e4097_ {
                                                            if _e4097_ {
                                                            } else {
                                                                break;
                                                            }
                                                            weight_grads.member[_e3981_] = vec4<f32>(bitcast<f32>(select(_e4022_, 0u, _e4027_)), bitcast<f32>(select(_e4031_, 0u, _e4036_)), bitcast<f32>(select(_e4079_, 0u, _e4084_)), bitcast<f32>(select(_e4088_, 0u, _e4093_)));
                                                        }
                                                    }
                                                    let _e4101_ = (_e3253_ + 7u);
                                                    let _e4104_ = bitcast<u32>(_e3243_[1].x);
                                                    let _e4105_ = (_e4104_ & 2139095040u);
                                                    if (_e4105_ == 2139095040u) {
                                                        phi_7289_ = true;
                                                    } else {
                                                        phi_7289_ = (_e4105_ == 0u);
                                                    }
                                                    let _e4109_ = phi_7289_;
                                                    let _e4112_ = bitcast<u32>(_e3243_[1].y);
                                                    let _e4113_ = (_e4112_ & 2139095040u);
                                                    if (_e4113_ == 2139095040u) {
                                                        phi_7305_ = true;
                                                    } else {
                                                        phi_7305_ = (_e4113_ == 0u);
                                                    }
                                                    let _e4117_ = phi_7305_;
                                                    if _e3274_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3257_] = bitcast<f32>(select(_e4104_, 0u, _e4109_));
                                                    if _e3274_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3257_] = bitcast<f32>(select(_e4112_, 0u, _e4117_));
                                                    workgroupBarrier();
                                                    phi_7324_ = 128u;
                                                    loop {
                                                        let _e4121_ = phi_7324_;
                                                        let _e4122_ = (_e4121_ > 0u);
                                                        if _e4122_ {
                                                            if (_e3257_ < _e4121_) {
                                                                let _e4124_ = (_e3257_ + _e4121_);
                                                                let _e4125_ = (_e4124_ < 320u);
                                                                if _e4125_ {
                                                                } else {
                                                                    phi_11626_ = true;
                                                                    break;
                                                                }
                                                                let _e4127_ = buf_l[_e4124_];
                                                                if _e3274_ {
                                                                } else {
                                                                    phi_11626_ = true;
                                                                    break;
                                                                }
                                                                let _e4128_ = buf_l[_e3257_];
                                                                buf_l[_e3257_] = (_e4128_ + _e4127_);
                                                                if _e4125_ {
                                                                } else {
                                                                    phi_11626_ = true;
                                                                    break;
                                                                }
                                                                let _e4131_ = buf_r[_e4124_];
                                                                if _e3274_ {
                                                                } else {
                                                                    phi_11626_ = true;
                                                                    break;
                                                                }
                                                                let _e4132_ = buf_r[_e3257_];
                                                                buf_r[_e3257_] = (_e4132_ + _e4131_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7325_ = (_e4121_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7325_ = u32();
                                                        }
                                                        let _e4137_ = phi_7325_;
                                                        phi_7324_ = _e4137_;
                                                        phi_11626_ = _e4077_;
                                                        if !(_e4122_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4140_ = phi_11626_;
                                                    if _e4140_ {
                                                        break;
                                                    }
                                                    let _e4141_ = buf_l[0];
                                                    let _e4142_ = bitcast<u32>(_e4141_);
                                                    let _e4143_ = (_e4142_ & 2139095040u);
                                                    if (_e4143_ == 2139095040u) {
                                                        phi_7385_ = true;
                                                    } else {
                                                        phi_7385_ = (_e4143_ == 0u);
                                                    }
                                                    let _e4147_ = phi_7385_;
                                                    let _e4150_ = buf_r[0];
                                                    let _e4151_ = bitcast<u32>(_e4150_);
                                                    let _e4152_ = (_e4151_ & 2139095040u);
                                                    if (_e4152_ == 2139095040u) {
                                                        phi_7403_ = true;
                                                    } else {
                                                        phi_7403_ = (_e4152_ == 0u);
                                                    }
                                                    let _e4156_ = phi_7403_;
                                                    workgroupBarrier();
                                                    let _e4161_ = bitcast<u32>(_e3243_[1].z);
                                                    let _e4162_ = (_e4161_ & 2139095040u);
                                                    if (_e4162_ == 2139095040u) {
                                                        phi_7422_ = true;
                                                    } else {
                                                        phi_7422_ = (_e4162_ == 0u);
                                                    }
                                                    let _e4166_ = phi_7422_;
                                                    let _e4169_ = bitcast<u32>(_e3243_[1].w);
                                                    let _e4170_ = (_e4169_ & 2139095040u);
                                                    if (_e4170_ == 2139095040u) {
                                                        phi_7438_ = true;
                                                    } else {
                                                        phi_7438_ = (_e4170_ == 0u);
                                                    }
                                                    let _e4174_ = phi_7438_;
                                                    if _e3274_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3257_] = bitcast<f32>(select(_e4161_, 0u, _e4166_));
                                                    if _e3274_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3257_] = bitcast<f32>(select(_e4169_, 0u, _e4174_));
                                                    workgroupBarrier();
                                                    phi_7457_ = 128u;
                                                    loop {
                                                        let _e4178_ = phi_7457_;
                                                        let _e4179_ = (_e4178_ > 0u);
                                                        if _e4179_ {
                                                            if (_e3257_ < _e4178_) {
                                                                let _e4181_ = (_e3257_ + _e4178_);
                                                                let _e4182_ = (_e4181_ < 320u);
                                                                if _e4182_ {
                                                                } else {
                                                                    phi_11640_ = true;
                                                                    break;
                                                                }
                                                                let _e4184_ = buf_l[_e4181_];
                                                                if _e3274_ {
                                                                } else {
                                                                    phi_11640_ = true;
                                                                    break;
                                                                }
                                                                let _e4185_ = buf_l[_e3257_];
                                                                buf_l[_e3257_] = (_e4185_ + _e4184_);
                                                                if _e4182_ {
                                                                } else {
                                                                    phi_11640_ = true;
                                                                    break;
                                                                }
                                                                let _e4188_ = buf_r[_e4181_];
                                                                if _e3274_ {
                                                                } else {
                                                                    phi_11640_ = true;
                                                                    break;
                                                                }
                                                                let _e4189_ = buf_r[_e3257_];
                                                                buf_r[_e3257_] = (_e4189_ + _e4188_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7458_ = (_e4178_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7458_ = u32();
                                                        }
                                                        let _e4194_ = phi_7458_;
                                                        phi_7457_ = _e4194_;
                                                        phi_11640_ = _e4140_;
                                                        if !(_e4179_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4197_ = phi_11640_;
                                                    if _e4197_ {
                                                        break;
                                                    }
                                                    let _e4198_ = buf_l[0];
                                                    let _e4199_ = bitcast<u32>(_e4198_);
                                                    let _e4200_ = (_e4199_ & 2139095040u);
                                                    if (_e4200_ == 2139095040u) {
                                                        phi_7518_ = true;
                                                    } else {
                                                        phi_7518_ = (_e4200_ == 0u);
                                                    }
                                                    let _e4204_ = phi_7518_;
                                                    let _e4207_ = buf_r[0];
                                                    let _e4208_ = bitcast<u32>(_e4207_);
                                                    let _e4209_ = (_e4208_ & 2139095040u);
                                                    if (_e4209_ == 2139095040u) {
                                                        phi_7536_ = true;
                                                    } else {
                                                        phi_7536_ = (_e4209_ == 0u);
                                                    }
                                                    let _e4213_ = phi_7536_;
                                                    workgroupBarrier();
                                                    if _e3375_ {
                                                        let _e4217_ = (_e4101_ < _e138_);
                                                        if _e4217_ {
                                                            if _e4217_ {
                                                            } else {
                                                                break;
                                                            }
                                                            weight_grads.member[_e4101_] = vec4<f32>(bitcast<f32>(select(_e4142_, 0u, _e4147_)), bitcast<f32>(select(_e4151_, 0u, _e4156_)), bitcast<f32>(select(_e4199_, 0u, _e4204_)), bitcast<f32>(select(_e4208_, 0u, _e4213_)));
                                                        }
                                                    }
                                                    let _e4221_ = (_e3253_ + 8u);
                                                    let _e4224_ = bitcast<u32>(_e3243_[2].x);
                                                    let _e4225_ = (_e4224_ & 2139095040u);
                                                    if (_e4225_ == 2139095040u) {
                                                        phi_7572_ = true;
                                                    } else {
                                                        phi_7572_ = (_e4225_ == 0u);
                                                    }
                                                    let _e4229_ = phi_7572_;
                                                    let _e4232_ = bitcast<u32>(_e3243_[2].y);
                                                    let _e4233_ = (_e4232_ & 2139095040u);
                                                    if (_e4233_ == 2139095040u) {
                                                        phi_7588_ = true;
                                                    } else {
                                                        phi_7588_ = (_e4233_ == 0u);
                                                    }
                                                    let _e4237_ = phi_7588_;
                                                    if _e3274_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3257_] = bitcast<f32>(select(_e4224_, 0u, _e4229_));
                                                    if _e3274_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3257_] = bitcast<f32>(select(_e4232_, 0u, _e4237_));
                                                    workgroupBarrier();
                                                    phi_7607_ = 128u;
                                                    loop {
                                                        let _e4241_ = phi_7607_;
                                                        let _e4242_ = (_e4241_ > 0u);
                                                        if _e4242_ {
                                                            if (_e3257_ < _e4241_) {
                                                                let _e4244_ = (_e3257_ + _e4241_);
                                                                let _e4245_ = (_e4244_ < 320u);
                                                                if _e4245_ {
                                                                } else {
                                                                    phi_11652_ = true;
                                                                    break;
                                                                }
                                                                let _e4247_ = buf_l[_e4244_];
                                                                if _e3274_ {
                                                                } else {
                                                                    phi_11652_ = true;
                                                                    break;
                                                                }
                                                                let _e4248_ = buf_l[_e3257_];
                                                                buf_l[_e3257_] = (_e4248_ + _e4247_);
                                                                if _e4245_ {
                                                                } else {
                                                                    phi_11652_ = true;
                                                                    break;
                                                                }
                                                                let _e4251_ = buf_r[_e4244_];
                                                                if _e3274_ {
                                                                } else {
                                                                    phi_11652_ = true;
                                                                    break;
                                                                }
                                                                let _e4252_ = buf_r[_e3257_];
                                                                buf_r[_e3257_] = (_e4252_ + _e4251_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7608_ = (_e4241_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7608_ = u32();
                                                        }
                                                        let _e4257_ = phi_7608_;
                                                        phi_7607_ = _e4257_;
                                                        phi_11652_ = _e4197_;
                                                        if !(_e4242_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4260_ = phi_11652_;
                                                    if _e4260_ {
                                                        break;
                                                    }
                                                    let _e4261_ = buf_l[0];
                                                    let _e4262_ = bitcast<u32>(_e4261_);
                                                    let _e4263_ = (_e4262_ & 2139095040u);
                                                    if (_e4263_ == 2139095040u) {
                                                        phi_7668_ = true;
                                                    } else {
                                                        phi_7668_ = (_e4263_ == 0u);
                                                    }
                                                    let _e4267_ = phi_7668_;
                                                    let _e4270_ = buf_r[0];
                                                    let _e4271_ = bitcast<u32>(_e4270_);
                                                    let _e4272_ = (_e4271_ & 2139095040u);
                                                    if (_e4272_ == 2139095040u) {
                                                        phi_7686_ = true;
                                                    } else {
                                                        phi_7686_ = (_e4272_ == 0u);
                                                    }
                                                    let _e4276_ = phi_7686_;
                                                    workgroupBarrier();
                                                    let _e4281_ = bitcast<u32>(_e3243_[2].z);
                                                    let _e4282_ = (_e4281_ & 2139095040u);
                                                    if (_e4282_ == 2139095040u) {
                                                        phi_7705_ = true;
                                                    } else {
                                                        phi_7705_ = (_e4282_ == 0u);
                                                    }
                                                    let _e4286_ = phi_7705_;
                                                    let _e4289_ = bitcast<u32>(_e3243_[2].w);
                                                    let _e4290_ = (_e4289_ & 2139095040u);
                                                    if (_e4290_ == 2139095040u) {
                                                        phi_7721_ = true;
                                                    } else {
                                                        phi_7721_ = (_e4290_ == 0u);
                                                    }
                                                    let _e4294_ = phi_7721_;
                                                    if _e3274_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3257_] = bitcast<f32>(select(_e4281_, 0u, _e4286_));
                                                    if _e3274_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3257_] = bitcast<f32>(select(_e4289_, 0u, _e4294_));
                                                    workgroupBarrier();
                                                    phi_7740_ = 128u;
                                                    loop {
                                                        let _e4298_ = phi_7740_;
                                                        let _e4299_ = (_e4298_ > 0u);
                                                        if _e4299_ {
                                                            if (_e3257_ < _e4298_) {
                                                                let _e4301_ = (_e3257_ + _e4298_);
                                                                let _e4302_ = (_e4301_ < 320u);
                                                                if _e4302_ {
                                                                } else {
                                                                    phi_11666_ = true;
                                                                    break;
                                                                }
                                                                let _e4304_ = buf_l[_e4301_];
                                                                if _e3274_ {
                                                                } else {
                                                                    phi_11666_ = true;
                                                                    break;
                                                                }
                                                                let _e4305_ = buf_l[_e3257_];
                                                                buf_l[_e3257_] = (_e4305_ + _e4304_);
                                                                if _e4302_ {
                                                                } else {
                                                                    phi_11666_ = true;
                                                                    break;
                                                                }
                                                                let _e4308_ = buf_r[_e4301_];
                                                                if _e3274_ {
                                                                } else {
                                                                    phi_11666_ = true;
                                                                    break;
                                                                }
                                                                let _e4309_ = buf_r[_e3257_];
                                                                buf_r[_e3257_] = (_e4309_ + _e4308_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7741_ = (_e4298_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7741_ = u32();
                                                        }
                                                        let _e4314_ = phi_7741_;
                                                        phi_7740_ = _e4314_;
                                                        phi_11666_ = _e4260_;
                                                        if !(_e4299_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4317_ = phi_11666_;
                                                    if _e4317_ {
                                                        break;
                                                    }
                                                    let _e4318_ = buf_l[0];
                                                    let _e4319_ = bitcast<u32>(_e4318_);
                                                    let _e4320_ = (_e4319_ & 2139095040u);
                                                    if (_e4320_ == 2139095040u) {
                                                        phi_7801_ = true;
                                                    } else {
                                                        phi_7801_ = (_e4320_ == 0u);
                                                    }
                                                    let _e4324_ = phi_7801_;
                                                    let _e4327_ = buf_r[0];
                                                    let _e4328_ = bitcast<u32>(_e4327_);
                                                    let _e4329_ = (_e4328_ & 2139095040u);
                                                    if (_e4329_ == 2139095040u) {
                                                        phi_7819_ = true;
                                                    } else {
                                                        phi_7819_ = (_e4329_ == 0u);
                                                    }
                                                    let _e4333_ = phi_7819_;
                                                    workgroupBarrier();
                                                    if _e3375_ {
                                                        let _e4337_ = (_e4221_ < _e138_);
                                                        if _e4337_ {
                                                            if _e4337_ {
                                                            } else {
                                                                break;
                                                            }
                                                            weight_grads.member[_e4221_] = vec4<f32>(bitcast<f32>(select(_e4262_, 0u, _e4267_)), bitcast<f32>(select(_e4271_, 0u, _e4276_)), bitcast<f32>(select(_e4319_, 0u, _e4324_)), bitcast<f32>(select(_e4328_, 0u, _e4333_)));
                                                        }
                                                    }
                                                    let _e4341_ = (_e3253_ + 9u);
                                                    let _e4344_ = bitcast<u32>(_e3241_[0].x);
                                                    let _e4345_ = (_e4344_ & 2139095040u);
                                                    if (_e4345_ == 2139095040u) {
                                                        phi_7855_ = true;
                                                    } else {
                                                        phi_7855_ = (_e4345_ == 0u);
                                                    }
                                                    let _e4349_ = phi_7855_;
                                                    let _e4352_ = bitcast<u32>(_e3241_[0].y);
                                                    let _e4353_ = (_e4352_ & 2139095040u);
                                                    if (_e4353_ == 2139095040u) {
                                                        phi_7871_ = true;
                                                    } else {
                                                        phi_7871_ = (_e4353_ == 0u);
                                                    }
                                                    let _e4357_ = phi_7871_;
                                                    if _e3274_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3257_] = bitcast<f32>(select(_e4344_, 0u, _e4349_));
                                                    if _e3274_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3257_] = bitcast<f32>(select(_e4352_, 0u, _e4357_));
                                                    workgroupBarrier();
                                                    phi_7890_ = 128u;
                                                    loop {
                                                        let _e4361_ = phi_7890_;
                                                        let _e4362_ = (_e4361_ > 0u);
                                                        if _e4362_ {
                                                            if (_e3257_ < _e4361_) {
                                                                let _e4364_ = (_e3257_ + _e4361_);
                                                                let _e4365_ = (_e4364_ < 320u);
                                                                if _e4365_ {
                                                                } else {
                                                                    phi_11678_ = true;
                                                                    break;
                                                                }
                                                                let _e4367_ = buf_l[_e4364_];
                                                                if _e3274_ {
                                                                } else {
                                                                    phi_11678_ = true;
                                                                    break;
                                                                }
                                                                let _e4368_ = buf_l[_e3257_];
                                                                buf_l[_e3257_] = (_e4368_ + _e4367_);
                                                                if _e4365_ {
                                                                } else {
                                                                    phi_11678_ = true;
                                                                    break;
                                                                }
                                                                let _e4371_ = buf_r[_e4364_];
                                                                if _e3274_ {
                                                                } else {
                                                                    phi_11678_ = true;
                                                                    break;
                                                                }
                                                                let _e4372_ = buf_r[_e3257_];
                                                                buf_r[_e3257_] = (_e4372_ + _e4371_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7891_ = (_e4361_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7891_ = u32();
                                                        }
                                                        let _e4377_ = phi_7891_;
                                                        phi_7890_ = _e4377_;
                                                        phi_11678_ = _e4317_;
                                                        if !(_e4362_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4380_ = phi_11678_;
                                                    if _e4380_ {
                                                        break;
                                                    }
                                                    let _e4381_ = buf_l[0];
                                                    let _e4382_ = bitcast<u32>(_e4381_);
                                                    let _e4383_ = (_e4382_ & 2139095040u);
                                                    if (_e4383_ == 2139095040u) {
                                                        phi_7951_ = true;
                                                    } else {
                                                        phi_7951_ = (_e4383_ == 0u);
                                                    }
                                                    let _e4387_ = phi_7951_;
                                                    let _e4390_ = buf_r[0];
                                                    let _e4391_ = bitcast<u32>(_e4390_);
                                                    let _e4392_ = (_e4391_ & 2139095040u);
                                                    if (_e4392_ == 2139095040u) {
                                                        phi_7969_ = true;
                                                    } else {
                                                        phi_7969_ = (_e4392_ == 0u);
                                                    }
                                                    let _e4396_ = phi_7969_;
                                                    workgroupBarrier();
                                                    let _e4401_ = bitcast<u32>(_e3241_[0].z);
                                                    let _e4402_ = (_e4401_ & 2139095040u);
                                                    if (_e4402_ == 2139095040u) {
                                                        phi_7988_ = true;
                                                    } else {
                                                        phi_7988_ = (_e4402_ == 0u);
                                                    }
                                                    let _e4406_ = phi_7988_;
                                                    let _e4409_ = bitcast<u32>(_e3241_[0].w);
                                                    let _e4410_ = (_e4409_ & 2139095040u);
                                                    if (_e4410_ == 2139095040u) {
                                                        phi_8004_ = true;
                                                    } else {
                                                        phi_8004_ = (_e4410_ == 0u);
                                                    }
                                                    let _e4414_ = phi_8004_;
                                                    if _e3274_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3257_] = bitcast<f32>(select(_e4401_, 0u, _e4406_));
                                                    if _e3274_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3257_] = bitcast<f32>(select(_e4409_, 0u, _e4414_));
                                                    workgroupBarrier();
                                                    phi_8023_ = 128u;
                                                    loop {
                                                        let _e4418_ = phi_8023_;
                                                        let _e4419_ = (_e4418_ > 0u);
                                                        if _e4419_ {
                                                            if (_e3257_ < _e4418_) {
                                                                let _e4421_ = (_e3257_ + _e4418_);
                                                                let _e4422_ = (_e4421_ < 320u);
                                                                if _e4422_ {
                                                                } else {
                                                                    phi_11692_ = true;
                                                                    break;
                                                                }
                                                                let _e4424_ = buf_l[_e4421_];
                                                                if _e3274_ {
                                                                } else {
                                                                    phi_11692_ = true;
                                                                    break;
                                                                }
                                                                let _e4425_ = buf_l[_e3257_];
                                                                buf_l[_e3257_] = (_e4425_ + _e4424_);
                                                                if _e4422_ {
                                                                } else {
                                                                    phi_11692_ = true;
                                                                    break;
                                                                }
                                                                let _e4428_ = buf_r[_e4421_];
                                                                if _e3274_ {
                                                                } else {
                                                                    phi_11692_ = true;
                                                                    break;
                                                                }
                                                                let _e4429_ = buf_r[_e3257_];
                                                                buf_r[_e3257_] = (_e4429_ + _e4428_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_8024_ = (_e4418_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_8024_ = u32();
                                                        }
                                                        let _e4434_ = phi_8024_;
                                                        phi_8023_ = _e4434_;
                                                        phi_11692_ = _e4380_;
                                                        if !(_e4419_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4437_ = phi_11692_;
                                                    if _e4437_ {
                                                        break;
                                                    }
                                                    let _e4438_ = buf_l[0];
                                                    let _e4439_ = bitcast<u32>(_e4438_);
                                                    let _e4440_ = (_e4439_ & 2139095040u);
                                                    if (_e4440_ == 2139095040u) {
                                                        phi_8084_ = true;
                                                    } else {
                                                        phi_8084_ = (_e4440_ == 0u);
                                                    }
                                                    let _e4444_ = phi_8084_;
                                                    let _e4447_ = buf_r[0];
                                                    let _e4448_ = bitcast<u32>(_e4447_);
                                                    let _e4449_ = (_e4448_ & 2139095040u);
                                                    if (_e4449_ == 2139095040u) {
                                                        phi_8102_ = true;
                                                    } else {
                                                        phi_8102_ = (_e4449_ == 0u);
                                                    }
                                                    let _e4453_ = phi_8102_;
                                                    workgroupBarrier();
                                                    if _e3375_ {
                                                        let _e4457_ = (_e4341_ < _e138_);
                                                        if _e4457_ {
                                                            if _e4457_ {
                                                            } else {
                                                                break;
                                                            }
                                                            weight_grads.member[_e4341_] = vec4<f32>(bitcast<f32>(select(_e4382_, 0u, _e4387_)), bitcast<f32>(select(_e4391_, 0u, _e4396_)), bitcast<f32>(select(_e4439_, 0u, _e4444_)), bitcast<f32>(select(_e4448_, 0u, _e4453_)));
                                                        }
                                                    }
                                                    let _e4461_ = (_e3253_ + 10u);
                                                    let _e4464_ = bitcast<u32>(_e3241_[1].x);
                                                    let _e4465_ = (_e4464_ & 2139095040u);
                                                    if (_e4465_ == 2139095040u) {
                                                        phi_8138_ = true;
                                                    } else {
                                                        phi_8138_ = (_e4465_ == 0u);
                                                    }
                                                    let _e4469_ = phi_8138_;
                                                    let _e4472_ = bitcast<u32>(_e3241_[1].y);
                                                    let _e4473_ = (_e4472_ & 2139095040u);
                                                    if (_e4473_ == 2139095040u) {
                                                        phi_8154_ = true;
                                                    } else {
                                                        phi_8154_ = (_e4473_ == 0u);
                                                    }
                                                    let _e4477_ = phi_8154_;
                                                    if _e3274_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3257_] = bitcast<f32>(select(_e4464_, 0u, _e4469_));
                                                    if _e3274_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3257_] = bitcast<f32>(select(_e4472_, 0u, _e4477_));
                                                    workgroupBarrier();
                                                    phi_8173_ = 128u;
                                                    loop {
                                                        let _e4481_ = phi_8173_;
                                                        let _e4482_ = (_e4481_ > 0u);
                                                        if _e4482_ {
                                                            if (_e3257_ < _e4481_) {
                                                                let _e4484_ = (_e3257_ + _e4481_);
                                                                let _e4485_ = (_e4484_ < 320u);
                                                                if _e4485_ {
                                                                } else {
                                                                    phi_11704_ = true;
                                                                    break;
                                                                }
                                                                let _e4487_ = buf_l[_e4484_];
                                                                if _e3274_ {
                                                                } else {
                                                                    phi_11704_ = true;
                                                                    break;
                                                                }
                                                                let _e4488_ = buf_l[_e3257_];
                                                                buf_l[_e3257_] = (_e4488_ + _e4487_);
                                                                if _e4485_ {
                                                                } else {
                                                                    phi_11704_ = true;
                                                                    break;
                                                                }
                                                                let _e4491_ = buf_r[_e4484_];
                                                                if _e3274_ {
                                                                } else {
                                                                    phi_11704_ = true;
                                                                    break;
                                                                }
                                                                let _e4492_ = buf_r[_e3257_];
                                                                buf_r[_e3257_] = (_e4492_ + _e4491_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_8174_ = (_e4481_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_8174_ = u32();
                                                        }
                                                        let _e4497_ = phi_8174_;
                                                        phi_8173_ = _e4497_;
                                                        phi_11704_ = _e4437_;
                                                        if !(_e4482_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4500_ = phi_11704_;
                                                    if _e4500_ {
                                                        break;
                                                    }
                                                    let _e4501_ = buf_l[0];
                                                    let _e4502_ = bitcast<u32>(_e4501_);
                                                    let _e4503_ = (_e4502_ & 2139095040u);
                                                    if (_e4503_ == 2139095040u) {
                                                        phi_8234_ = true;
                                                    } else {
                                                        phi_8234_ = (_e4503_ == 0u);
                                                    }
                                                    let _e4507_ = phi_8234_;
                                                    let _e4510_ = buf_r[0];
                                                    let _e4511_ = bitcast<u32>(_e4510_);
                                                    let _e4512_ = (_e4511_ & 2139095040u);
                                                    if (_e4512_ == 2139095040u) {
                                                        phi_8252_ = true;
                                                    } else {
                                                        phi_8252_ = (_e4512_ == 0u);
                                                    }
                                                    let _e4516_ = phi_8252_;
                                                    workgroupBarrier();
                                                    let _e4521_ = bitcast<u32>(_e3241_[1].z);
                                                    let _e4522_ = (_e4521_ & 2139095040u);
                                                    if (_e4522_ == 2139095040u) {
                                                        phi_8271_ = true;
                                                    } else {
                                                        phi_8271_ = (_e4522_ == 0u);
                                                    }
                                                    let _e4526_ = phi_8271_;
                                                    let _e4529_ = bitcast<u32>(_e3241_[1].w);
                                                    let _e4530_ = (_e4529_ & 2139095040u);
                                                    if (_e4530_ == 2139095040u) {
                                                        phi_8287_ = true;
                                                    } else {
                                                        phi_8287_ = (_e4530_ == 0u);
                                                    }
                                                    let _e4534_ = phi_8287_;
                                                    if _e3274_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3257_] = bitcast<f32>(select(_e4521_, 0u, _e4526_));
                                                    if _e3274_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3257_] = bitcast<f32>(select(_e4529_, 0u, _e4534_));
                                                    workgroupBarrier();
                                                    phi_8306_ = 128u;
                                                    loop {
                                                        let _e4538_ = phi_8306_;
                                                        let _e4539_ = (_e4538_ > 0u);
                                                        if _e4539_ {
                                                            if (_e3257_ < _e4538_) {
                                                                let _e4541_ = (_e3257_ + _e4538_);
                                                                let _e4542_ = (_e4541_ < 320u);
                                                                if _e4542_ {
                                                                } else {
                                                                    phi_11718_ = true;
                                                                    break;
                                                                }
                                                                let _e4544_ = buf_l[_e4541_];
                                                                if _e3274_ {
                                                                } else {
                                                                    phi_11718_ = true;
                                                                    break;
                                                                }
                                                                let _e4545_ = buf_l[_e3257_];
                                                                buf_l[_e3257_] = (_e4545_ + _e4544_);
                                                                if _e4542_ {
                                                                } else {
                                                                    phi_11718_ = true;
                                                                    break;
                                                                }
                                                                let _e4548_ = buf_r[_e4541_];
                                                                if _e3274_ {
                                                                } else {
                                                                    phi_11718_ = true;
                                                                    break;
                                                                }
                                                                let _e4549_ = buf_r[_e3257_];
                                                                buf_r[_e3257_] = (_e4549_ + _e4548_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_8307_ = (_e4538_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_8307_ = u32();
                                                        }
                                                        let _e4554_ = phi_8307_;
                                                        phi_8306_ = _e4554_;
                                                        phi_11718_ = _e4500_;
                                                        if !(_e4539_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4557_ = phi_11718_;
                                                    if _e4557_ {
                                                        break;
                                                    }
                                                    let _e4558_ = buf_l[0];
                                                    let _e4559_ = bitcast<u32>(_e4558_);
                                                    let _e4560_ = (_e4559_ & 2139095040u);
                                                    if (_e4560_ == 2139095040u) {
                                                        phi_8367_ = true;
                                                    } else {
                                                        phi_8367_ = (_e4560_ == 0u);
                                                    }
                                                    let _e4564_ = phi_8367_;
                                                    let _e4567_ = buf_r[0];
                                                    let _e4568_ = bitcast<u32>(_e4567_);
                                                    let _e4569_ = (_e4568_ & 2139095040u);
                                                    if (_e4569_ == 2139095040u) {
                                                        phi_8385_ = true;
                                                    } else {
                                                        phi_8385_ = (_e4569_ == 0u);
                                                    }
                                                    let _e4573_ = phi_8385_;
                                                    workgroupBarrier();
                                                    if _e3375_ {
                                                        let _e4577_ = (_e4461_ < _e138_);
                                                        if _e4577_ {
                                                            if _e4577_ {
                                                            } else {
                                                                break;
                                                            }
                                                            weight_grads.member[_e4461_] = vec4<f32>(bitcast<f32>(select(_e4502_, 0u, _e4507_)), bitcast<f32>(select(_e4511_, 0u, _e4516_)), bitcast<f32>(select(_e4559_, 0u, _e4564_)), bitcast<f32>(select(_e4568_, 0u, _e4573_)));
                                                        }
                                                    }
                                                    let _e4581_ = (_e3253_ + 11u);
                                                    let _e4584_ = bitcast<u32>(_e3241_[2].x);
                                                    let _e4585_ = (_e4584_ & 2139095040u);
                                                    if (_e4585_ == 2139095040u) {
                                                        phi_8421_ = true;
                                                    } else {
                                                        phi_8421_ = (_e4585_ == 0u);
                                                    }
                                                    let _e4589_ = phi_8421_;
                                                    let _e4592_ = bitcast<u32>(_e3241_[2].y);
                                                    let _e4593_ = (_e4592_ & 2139095040u);
                                                    if (_e4593_ == 2139095040u) {
                                                        phi_8437_ = true;
                                                    } else {
                                                        phi_8437_ = (_e4593_ == 0u);
                                                    }
                                                    let _e4597_ = phi_8437_;
                                                    if _e3274_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3257_] = bitcast<f32>(select(_e4584_, 0u, _e4589_));
                                                    if _e3274_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3257_] = bitcast<f32>(select(_e4592_, 0u, _e4597_));
                                                    workgroupBarrier();
                                                    phi_8456_ = 128u;
                                                    loop {
                                                        let _e4601_ = phi_8456_;
                                                        let _e4602_ = (_e4601_ > 0u);
                                                        if _e4602_ {
                                                            if (_e3257_ < _e4601_) {
                                                                let _e4604_ = (_e3257_ + _e4601_);
                                                                let _e4605_ = (_e4604_ < 320u);
                                                                if _e4605_ {
                                                                } else {
                                                                    phi_11730_ = true;
                                                                    break;
                                                                }
                                                                let _e4607_ = buf_l[_e4604_];
                                                                if _e3274_ {
                                                                } else {
                                                                    phi_11730_ = true;
                                                                    break;
                                                                }
                                                                let _e4608_ = buf_l[_e3257_];
                                                                buf_l[_e3257_] = (_e4608_ + _e4607_);
                                                                if _e4605_ {
                                                                } else {
                                                                    phi_11730_ = true;
                                                                    break;
                                                                }
                                                                let _e4611_ = buf_r[_e4604_];
                                                                if _e3274_ {
                                                                } else {
                                                                    phi_11730_ = true;
                                                                    break;
                                                                }
                                                                let _e4612_ = buf_r[_e3257_];
                                                                buf_r[_e3257_] = (_e4612_ + _e4611_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_8457_ = (_e4601_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_8457_ = u32();
                                                        }
                                                        let _e4617_ = phi_8457_;
                                                        phi_8456_ = _e4617_;
                                                        phi_11730_ = _e4557_;
                                                        if !(_e4602_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4620_ = phi_11730_;
                                                    if _e4620_ {
                                                        break;
                                                    }
                                                    let _e4621_ = buf_l[0];
                                                    let _e4622_ = bitcast<u32>(_e4621_);
                                                    let _e4623_ = (_e4622_ & 2139095040u);
                                                    if (_e4623_ == 2139095040u) {
                                                        phi_8517_ = true;
                                                    } else {
                                                        phi_8517_ = (_e4623_ == 0u);
                                                    }
                                                    let _e4627_ = phi_8517_;
                                                    let _e4630_ = buf_r[0];
                                                    let _e4631_ = bitcast<u32>(_e4630_);
                                                    let _e4632_ = (_e4631_ & 2139095040u);
                                                    if (_e4632_ == 2139095040u) {
                                                        phi_8535_ = true;
                                                    } else {
                                                        phi_8535_ = (_e4632_ == 0u);
                                                    }
                                                    let _e4636_ = phi_8535_;
                                                    workgroupBarrier();
                                                    let _e4641_ = bitcast<u32>(_e3241_[2].z);
                                                    let _e4642_ = (_e4641_ & 2139095040u);
                                                    if (_e4642_ == 2139095040u) {
                                                        phi_8554_ = true;
                                                    } else {
                                                        phi_8554_ = (_e4642_ == 0u);
                                                    }
                                                    let _e4646_ = phi_8554_;
                                                    let _e4649_ = bitcast<u32>(_e3241_[2].w);
                                                    let _e4650_ = (_e4649_ & 2139095040u);
                                                    if (_e4650_ == 2139095040u) {
                                                        phi_8570_ = true;
                                                    } else {
                                                        phi_8570_ = (_e4650_ == 0u);
                                                    }
                                                    let _e4654_ = phi_8570_;
                                                    if _e3274_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3257_] = bitcast<f32>(select(_e4641_, 0u, _e4646_));
                                                    if _e3274_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3257_] = bitcast<f32>(select(_e4649_, 0u, _e4654_));
                                                    workgroupBarrier();
                                                    phi_8589_ = 128u;
                                                    loop {
                                                        let _e4658_ = phi_8589_;
                                                        let _e4659_ = (_e4658_ > 0u);
                                                        if _e4659_ {
                                                            if (_e3257_ < _e4658_) {
                                                                let _e4661_ = (_e3257_ + _e4658_);
                                                                let _e4662_ = (_e4661_ < 320u);
                                                                if _e4662_ {
                                                                } else {
                                                                    phi_11744_ = true;
                                                                    break;
                                                                }
                                                                let _e4664_ = buf_l[_e4661_];
                                                                if _e3274_ {
                                                                } else {
                                                                    phi_11744_ = true;
                                                                    break;
                                                                }
                                                                let _e4665_ = buf_l[_e3257_];
                                                                buf_l[_e3257_] = (_e4665_ + _e4664_);
                                                                if _e4662_ {
                                                                } else {
                                                                    phi_11744_ = true;
                                                                    break;
                                                                }
                                                                let _e4668_ = buf_r[_e4661_];
                                                                if _e3274_ {
                                                                } else {
                                                                    phi_11744_ = true;
                                                                    break;
                                                                }
                                                                let _e4669_ = buf_r[_e3257_];
                                                                buf_r[_e3257_] = (_e4669_ + _e4668_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_8590_ = (_e4658_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_8590_ = u32();
                                                        }
                                                        let _e4674_ = phi_8590_;
                                                        phi_8589_ = _e4674_;
                                                        phi_11744_ = _e4620_;
                                                        if !(_e4659_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4677_ = phi_11744_;
                                                    if _e4677_ {
                                                        break;
                                                    }
                                                    let _e4678_ = buf_l[0];
                                                    let _e4679_ = bitcast<u32>(_e4678_);
                                                    let _e4680_ = (_e4679_ & 2139095040u);
                                                    if (_e4680_ == 2139095040u) {
                                                        phi_8650_ = true;
                                                    } else {
                                                        phi_8650_ = (_e4680_ == 0u);
                                                    }
                                                    let _e4684_ = phi_8650_;
                                                    let _e4687_ = buf_r[0];
                                                    let _e4688_ = bitcast<u32>(_e4687_);
                                                    let _e4689_ = (_e4688_ & 2139095040u);
                                                    if (_e4689_ == 2139095040u) {
                                                        phi_8668_ = true;
                                                    } else {
                                                        phi_8668_ = (_e4689_ == 0u);
                                                    }
                                                    let _e4693_ = phi_8668_;
                                                    workgroupBarrier();
                                                    if _e3375_ {
                                                        let _e4697_ = (_e4581_ < _e138_);
                                                        if _e4697_ {
                                                            if _e4697_ {
                                                            } else {
                                                                break;
                                                            }
                                                            weight_grads.member[_e4581_] = vec4<f32>(bitcast<f32>(select(_e4622_, 0u, _e4627_)), bitcast<f32>(select(_e4631_, 0u, _e4636_)), bitcast<f32>(select(_e4679_, 0u, _e4684_)), bitcast<f32>(select(_e4688_, 0u, _e4693_)));
                                                        }
                                                    }
                                                    phi_11764_ = _e4677_;
                                                }
                                                let _e4701_ = phi_11764_;
                                                let _e4702_ = bitcast<u32>(_e3239_);
                                                let _e4703_ = (_e4702_ & 2139095040u);
                                                if (_e4703_ == 2139095040u) {
                                                    phi_8700_ = true;
                                                } else {
                                                    phi_8700_ = (_e4703_ == 0u);
                                                }
                                                let _e4707_ = phi_8700_;
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3257_] = bitcast<f32>(select(_e4702_, 0u, _e4707_));
                                                if _e3274_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3257_] = 0f;
                                                workgroupBarrier();
                                                phi_8735_ = 128u;
                                                loop {
                                                    let _e4711_ = phi_8735_;
                                                    let _e4712_ = (_e4711_ > 0u);
                                                    if _e4712_ {
                                                        if (_e3257_ < _e4711_) {
                                                            let _e4714_ = (_e3257_ + _e4711_);
                                                            let _e4715_ = (_e4714_ < 320u);
                                                            if _e4715_ {
                                                            } else {
                                                                phi_11756_ = true;
                                                                break;
                                                            }
                                                            let _e4717_ = buf_l[_e4714_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11756_ = true;
                                                                break;
                                                            }
                                                            let _e4718_ = buf_l[_e3257_];
                                                            buf_l[_e3257_] = (_e4718_ + _e4717_);
                                                            if _e4715_ {
                                                            } else {
                                                                phi_11756_ = true;
                                                                break;
                                                            }
                                                            let _e4721_ = buf_r[_e4714_];
                                                            if _e3274_ {
                                                            } else {
                                                                phi_11756_ = true;
                                                                break;
                                                            }
                                                            let _e4722_ = buf_r[_e3257_];
                                                            buf_r[_e3257_] = (_e4722_ + _e4721_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_8736_ = (_e4711_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_8736_ = u32();
                                                    }
                                                    let _e4727_ = phi_8736_;
                                                    phi_8735_ = _e4727_;
                                                    phi_11756_ = _e4701_;
                                                    if !(_e4712_) {
                                                        break;
                                                    }
                                                }
                                                let _e4730_ = phi_11756_;
                                                if _e4730_ {
                                                    break;
                                                }
                                                let _e4731_ = buf_l[0];
                                                let _e4732_ = bitcast<u32>(_e4731_);
                                                let _e4733_ = (_e4732_ & 2139095040u);
                                                if (_e4733_ == 2139095040u) {
                                                    phi_8796_ = true;
                                                } else {
                                                    phi_8796_ = (_e4733_ == 0u);
                                                }
                                                let _e4737_ = phi_8796_;
                                                workgroupBarrier();
                                                if _e3375_ {
                                                    let _e4740_ = (_e3253_ + 12u);
                                                    let _e4742_ = (_e4740_ < _e138_);
                                                    if _e4742_ {
                                                        if _e4742_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e4740_] = vec4<f32>(bitcast<f32>(select(_e4732_, 0u, _e4737_)), 0f, 0f, 0f);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    if (_e159_ != 1u) {
                                    } else {
                                        let _e4748_ = uniforms.member.member_6_;
                                        let _e4750_ = ((_e4748_ & 1u) != 0u);
                                        let _e4753_ = uniforms.member.member_5_;
                                        let _e4754_ = (_e4753_ == 3u);
                                        let _e4755_ = select(1u, 2u, _e4754_);
                                        let _e4756_ = (_e4753_ != 0u);
                                        let _e4759_ = (_e123_.x * 256u);
                                        if (_e123_.z >= _e152_) {
                                        } else {
                                            if (_e4759_ >= _e143_) {
                                            } else {
                                                let _e4762_ = (_e4759_ + _e140_);
                                                if (_e4762_ >= _e143_) {
                                                    phi_11126_ = false;
                                                    phi_9510_ = type_20_(0f, 0f);
                                                } else {
                                                    let _e4764_ = select(6u, 3u, _e4750_);
                                                    phi_8870_ = 0u;
                                                    phi_8873_ = 0f;
                                                    phi_8875_ = 0f;
                                                    loop {
                                                        let _e4766_ = phi_8870_;
                                                        let _e4768_ = phi_8873_;
                                                        let _e4770_ = phi_8875_;
                                                        local_56_ = _e4770_;
                                                        local_57_ = _e4768_;
                                                        let _e4771_ = (_e4766_ < _e149_);
                                                        if _e4771_ {
                                                            let _e4773_ = ((_e123_.z * _e149_) + _e4766_);
                                                            let _e4774_ = (_e4773_ * 16u);
                                                            let _e4775_ = (_e4774_ + 12u);
                                                            let _e4776_ = (_e4775_ < _e130_);
                                                            if _e4776_ {
                                                                if _e4776_ {
                                                                } else {
                                                                    phi_11063_ = true;
                                                                    break;
                                                                }
                                                                let _e4779_ = readout_params.member[_e4775_];
                                                                phi_8898_ = _e4779_;
                                                            } else {
                                                                phi_8898_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4781_ = phi_8898_;
                                                            let _e4783_ = bitcast<u32>(_e4781_.x);
                                                            let _e4784_ = (_e4783_ & 2139095040u);
                                                            if (_e4784_ == 2139095040u) {
                                                                phi_8910_ = true;
                                                            } else {
                                                                phi_8910_ = (_e4784_ == 0u);
                                                            }
                                                            let _e4788_ = phi_8910_;
                                                            let _e4790_ = bitcast<f32>(select(_e4783_, 0u, _e4788_));
                                                            let _e4791_ = (_e4773_ * _e143_);
                                                            let _e4793_ = ((_e4791_ + _e4762_) * _e4764_);
                                                            let _e4794_ = (_e4793_ < _e128_);
                                                            if _e4794_ {
                                                                if _e4794_ {
                                                                } else {
                                                                    phi_11063_ = true;
                                                                    break;
                                                                }
                                                                let _e4797_ = l4_taps.member[_e4793_];
                                                                phi_8930_ = _e4797_;
                                                            } else {
                                                                phi_8930_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4799_ = phi_8930_;
                                                            let _e4800_ = (_e4793_ + 1u);
                                                            let _e4801_ = (_e4800_ < _e128_);
                                                            if _e4801_ {
                                                                if _e4801_ {
                                                                } else {
                                                                    phi_11063_ = true;
                                                                    break;
                                                                }
                                                                let _e4804_ = l4_taps.member[_e4800_];
                                                                phi_8943_ = _e4804_;
                                                            } else {
                                                                phi_8943_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4806_ = phi_8943_;
                                                            let _e4807_ = (_e4793_ + 2u);
                                                            let _e4808_ = (_e4807_ < _e128_);
                                                            if _e4808_ {
                                                                if _e4808_ {
                                                                } else {
                                                                    phi_11063_ = true;
                                                                    break;
                                                                }
                                                                let _e4811_ = l4_taps.member[_e4807_];
                                                                phi_8956_ = _e4811_;
                                                            } else {
                                                                phi_8956_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4813_ = phi_8956_;
                                                            let _e4814_ = (_e4774_ + 3u);
                                                            let _e4815_ = (_e4814_ < _e130_);
                                                            if _e4815_ {
                                                                if _e4815_ {
                                                                } else {
                                                                    phi_11063_ = true;
                                                                    break;
                                                                }
                                                                let _e4818_ = readout_params.member[_e4814_];
                                                                phi_8969_ = _e4818_;
                                                            } else {
                                                                phi_8969_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4820_ = phi_8969_;
                                                            let _e4821_ = (_e4774_ + 4u);
                                                            let _e4822_ = (_e4821_ < _e130_);
                                                            if _e4822_ {
                                                                if _e4822_ {
                                                                } else {
                                                                    phi_11063_ = true;
                                                                    break;
                                                                }
                                                                let _e4825_ = readout_params.member[_e4821_];
                                                                phi_8982_ = _e4825_;
                                                            } else {
                                                                phi_8982_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4827_ = phi_8982_;
                                                            let _e4828_ = (_e4774_ + 5u);
                                                            let _e4829_ = (_e4828_ < _e130_);
                                                            if _e4829_ {
                                                                if _e4829_ {
                                                                } else {
                                                                    phi_11063_ = true;
                                                                    break;
                                                                }
                                                                let _e4832_ = readout_params.member[_e4828_];
                                                                phi_8995_ = _e4832_;
                                                            } else {
                                                                phi_8995_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4834_ = phi_8995_;
                                                            let _e4882_ = (_e4762_ >= _e4755_);
                                                            if _e4882_ {
                                                                let _e4885_ = ((_e4791_ + (_e4762_ - _e4755_)) * _e4764_);
                                                                let _e4886_ = (_e4885_ < _e126_);
                                                                if _e4886_ {
                                                                    if _e4886_ {
                                                                    } else {
                                                                        phi_11063_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4889_ = l2_taps.member[_e4885_];
                                                                    phi_9062_ = _e4889_;
                                                                } else {
                                                                    phi_9062_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e4891_ = phi_9062_;
                                                                let _e4892_ = (_e4885_ + 1u);
                                                                let _e4893_ = (_e4892_ < _e126_);
                                                                if _e4893_ {
                                                                    if _e4893_ {
                                                                    } else {
                                                                        phi_11063_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4896_ = l2_taps.member[_e4892_];
                                                                    phi_9075_ = _e4896_;
                                                                } else {
                                                                    phi_9075_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e4898_ = phi_9075_;
                                                                let _e4899_ = (_e4885_ + 2u);
                                                                let _e4900_ = (_e4899_ < _e126_);
                                                                if _e4900_ {
                                                                    if _e4900_ {
                                                                    } else {
                                                                        phi_11063_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4903_ = l2_taps.member[_e4899_];
                                                                    phi_9088_ = _e4903_;
                                                                } else {
                                                                    phi_9088_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e4905_ = phi_9088_;
                                                                let _e4906_ = (_e4774_ < _e130_);
                                                                if _e4906_ {
                                                                    if _e4906_ {
                                                                    } else {
                                                                        phi_11063_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4909_ = readout_params.member[_e4774_];
                                                                    phi_9100_ = _e4909_;
                                                                } else {
                                                                    phi_9100_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e4911_ = phi_9100_;
                                                                let _e4912_ = (_e4774_ + 1u);
                                                                let _e4913_ = (_e4912_ < _e130_);
                                                                if _e4913_ {
                                                                    if _e4913_ {
                                                                    } else {
                                                                        phi_11063_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4916_ = readout_params.member[_e4912_];
                                                                    phi_9113_ = _e4916_;
                                                                } else {
                                                                    phi_9113_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e4918_ = phi_9113_;
                                                                let _e4919_ = (_e4774_ + 2u);
                                                                let _e4920_ = (_e4919_ < _e130_);
                                                                if _e4920_ {
                                                                    if _e4920_ {
                                                                    } else {
                                                                        phi_11063_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4923_ = readout_params.member[_e4919_];
                                                                    phi_9126_ = _e4923_;
                                                                } else {
                                                                    phi_9126_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e4925_ = phi_9126_;
                                                                phi_9174_ = (((((_e4891_.x * _e4911_.x) + (_e4898_.x * _e4918_.x)) + (_e4905_.x * _e4925_.x)) + (((_e4891_.y * _e4911_.y) + (_e4898_.y * _e4918_.y)) + (_e4905_.y * _e4925_.y))) + ((((_e4891_.z * _e4911_.z) + (_e4898_.z * _e4918_.z)) + (_e4905_.z * _e4925_.z)) + (((_e4891_.w * _e4911_.w) + (_e4898_.w * _e4918_.w)) + (_e4905_.w * _e4925_.w))));
                                                            } else {
                                                                phi_9174_ = 0f;
                                                            }
                                                            let _e4974_ = phi_9174_;
                                                            let _e4977_ = bitcast<u32>((_e4790_ * (_e4974_ + (((((_e4799_.x * _e4820_.x) + (_e4806_.x * _e4827_.x)) + (_e4813_.x * _e4834_.x)) + (((_e4799_.y * _e4820_.y) + (_e4806_.y * _e4827_.y)) + (_e4813_.y * _e4834_.y))) + ((((_e4799_.z * _e4820_.z) + (_e4806_.z * _e4827_.z)) + (_e4813_.z * _e4834_.z)) + (((_e4799_.w * _e4820_.w) + (_e4806_.w * _e4827_.w)) + (_e4813_.w * _e4834_.w)))))));
                                                            let _e4978_ = (_e4977_ & 2139095040u);
                                                            if (_e4978_ == 2139095040u) {
                                                                phi_9187_ = true;
                                                            } else {
                                                                phi_9187_ = (_e4978_ == 0u);
                                                            }
                                                            let _e4982_ = phi_9187_;
                                                            if _e4750_ {
                                                                phi_9475_ = _e4768_;
                                                            } else {
                                                                let _e4986_ = (_e4793_ + 3u);
                                                                let _e4987_ = (_e4986_ < _e128_);
                                                                if _e4987_ {
                                                                    if _e4987_ {
                                                                    } else {
                                                                        phi_11063_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4990_ = l4_taps.member[_e4986_];
                                                                    phi_9209_ = _e4990_;
                                                                } else {
                                                                    phi_9209_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e4992_ = phi_9209_;
                                                                let _e4993_ = (_e4793_ + 4u);
                                                                let _e4994_ = (_e4993_ < _e128_);
                                                                if _e4994_ {
                                                                    if _e4994_ {
                                                                    } else {
                                                                        phi_11063_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4997_ = l4_taps.member[_e4993_];
                                                                    phi_9222_ = _e4997_;
                                                                } else {
                                                                    phi_9222_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e4999_ = phi_9222_;
                                                                let _e5000_ = (_e4793_ + 5u);
                                                                let _e5001_ = (_e5000_ < _e128_);
                                                                if _e5001_ {
                                                                    if _e5001_ {
                                                                    } else {
                                                                        phi_11063_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5004_ = l4_taps.member[_e5000_];
                                                                    phi_9235_ = _e5004_;
                                                                } else {
                                                                    phi_9235_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5006_ = phi_9235_;
                                                                let _e5007_ = (_e4774_ + 9u);
                                                                let _e5008_ = (_e5007_ < _e130_);
                                                                if _e5008_ {
                                                                    if _e5008_ {
                                                                    } else {
                                                                        phi_11063_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5011_ = readout_params.member[_e5007_];
                                                                    phi_9248_ = _e5011_;
                                                                } else {
                                                                    phi_9248_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5013_ = phi_9248_;
                                                                let _e5014_ = (_e4774_ + 10u);
                                                                let _e5015_ = (_e5014_ < _e130_);
                                                                if _e5015_ {
                                                                    if _e5015_ {
                                                                    } else {
                                                                        phi_11063_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5018_ = readout_params.member[_e5014_];
                                                                    phi_9261_ = _e5018_;
                                                                } else {
                                                                    phi_9261_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5020_ = phi_9261_;
                                                                let _e5021_ = (_e4774_ + 11u);
                                                                let _e5022_ = (_e5021_ < _e130_);
                                                                if _e5022_ {
                                                                    if _e5022_ {
                                                                    } else {
                                                                        phi_11063_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5025_ = readout_params.member[_e5021_];
                                                                    phi_9274_ = _e5025_;
                                                                } else {
                                                                    phi_9274_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5027_ = phi_9274_;
                                                                if _e4882_ {
                                                                    let _e5077_ = ((_e4791_ + (_e4762_ - _e4755_)) * _e4764_);
                                                                    let _e5078_ = (_e5077_ + 3u);
                                                                    let _e5079_ = (_e5078_ < _e126_);
                                                                    if _e5079_ {
                                                                        if _e5079_ {
                                                                        } else {
                                                                            phi_11063_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5082_ = l2_taps.member[_e5078_];
                                                                        phi_9342_ = _e5082_;
                                                                    } else {
                                                                        phi_9342_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e5084_ = phi_9342_;
                                                                    let _e5085_ = (_e5077_ + 4u);
                                                                    let _e5086_ = (_e5085_ < _e126_);
                                                                    if _e5086_ {
                                                                        if _e5086_ {
                                                                        } else {
                                                                            phi_11063_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5089_ = l2_taps.member[_e5085_];
                                                                        phi_9355_ = _e5089_;
                                                                    } else {
                                                                        phi_9355_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e5091_ = phi_9355_;
                                                                    let _e5092_ = (_e5077_ + 5u);
                                                                    let _e5093_ = (_e5092_ < _e126_);
                                                                    if _e5093_ {
                                                                        if _e5093_ {
                                                                        } else {
                                                                            phi_11063_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5096_ = l2_taps.member[_e5092_];
                                                                        phi_9368_ = _e5096_;
                                                                    } else {
                                                                        phi_9368_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e5098_ = phi_9368_;
                                                                    let _e5099_ = (_e4774_ + 6u);
                                                                    let _e5100_ = (_e5099_ < _e130_);
                                                                    if _e5100_ {
                                                                        if _e5100_ {
                                                                        } else {
                                                                            phi_11063_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5103_ = readout_params.member[_e5099_];
                                                                        phi_9381_ = _e5103_;
                                                                    } else {
                                                                        phi_9381_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e5105_ = phi_9381_;
                                                                    let _e5106_ = (_e4774_ + 7u);
                                                                    let _e5107_ = (_e5106_ < _e130_);
                                                                    if _e5107_ {
                                                                        if _e5107_ {
                                                                        } else {
                                                                            phi_11063_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5110_ = readout_params.member[_e5106_];
                                                                        phi_9394_ = _e5110_;
                                                                    } else {
                                                                        phi_9394_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e5112_ = phi_9394_;
                                                                    let _e5113_ = (_e4774_ + 8u);
                                                                    let _e5114_ = (_e5113_ < _e130_);
                                                                    if _e5114_ {
                                                                        if _e5114_ {
                                                                        } else {
                                                                            phi_11063_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5117_ = readout_params.member[_e5113_];
                                                                        phi_9407_ = _e5117_;
                                                                    } else {
                                                                        phi_9407_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e5119_ = phi_9407_;
                                                                    phi_9455_ = (((((_e5084_.x * _e5105_.x) + (_e5091_.x * _e5112_.x)) + (_e5098_.x * _e5119_.x)) + (((_e5084_.y * _e5105_.y) + (_e5091_.y * _e5112_.y)) + (_e5098_.y * _e5119_.y))) + ((((_e5084_.z * _e5105_.z) + (_e5091_.z * _e5112_.z)) + (_e5098_.z * _e5119_.z)) + (((_e5084_.w * _e5105_.w) + (_e5091_.w * _e5112_.w)) + (_e5098_.w * _e5119_.w))));
                                                                } else {
                                                                    phi_9455_ = 0f;
                                                                }
                                                                let _e5168_ = phi_9455_;
                                                                let _e5171_ = bitcast<u32>((_e4790_ * (_e5168_ + (((((_e4992_.x * _e5013_.x) + (_e4999_.x * _e5020_.x)) + (_e5006_.x * _e5027_.x)) + (((_e4992_.y * _e5013_.y) + (_e4999_.y * _e5020_.y)) + (_e5006_.y * _e5027_.y))) + ((((_e4992_.z * _e5013_.z) + (_e4999_.z * _e5020_.z)) + (_e5006_.z * _e5027_.z)) + (((_e4992_.w * _e5013_.w) + (_e4999_.w * _e5020_.w)) + (_e5006_.w * _e5027_.w)))))));
                                                                let _e5172_ = (_e5171_ & 2139095040u);
                                                                if (_e5172_ == 2139095040u) {
                                                                    phi_9468_ = true;
                                                                } else {
                                                                    phi_9468_ = (_e5172_ == 0u);
                                                                }
                                                                let _e5176_ = phi_9468_;
                                                                phi_9475_ = (_e4768_ + bitcast<f32>(select(_e5171_, 0u, _e5176_)));
                                                            }
                                                            let _e5181_ = phi_9475_;
                                                            phi_8871_ = (_e4766_ + 1u);
                                                            phi_8874_ = _e5181_;
                                                            phi_8876_ = (_e4770_ + bitcast<f32>(select(_e4977_, 0u, _e4982_)));
                                                        } else {
                                                            phi_8871_ = u32();
                                                            phi_8874_ = f32();
                                                            phi_8876_ = f32();
                                                        }
                                                        let _e5184_ = phi_8871_;
                                                        let _e5186_ = phi_8874_;
                                                        let _e5188_ = phi_8876_;
                                                        phi_8870_ = _e5184_;
                                                        phi_8873_ = _e5186_;
                                                        phi_8875_ = _e5188_;
                                                        phi_11063_ = false;
                                                        if !(_e4771_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e5191_ = phi_11063_;
                                                    if _e5191_ {
                                                        break;
                                                    }
                                                    let _e5193_ = local_56_;
                                                    let _e5194_ = bitcast<u32>(_e5193_);
                                                    let _e5195_ = (_e5194_ & 2139095040u);
                                                    if (_e5195_ == 2139095040u) {
                                                        phi_9487_ = true;
                                                    } else {
                                                        phi_9487_ = (_e5195_ == 0u);
                                                    }
                                                    let _e5199_ = phi_9487_;
                                                    let _e5203_ = local_57_;
                                                    let _e5204_ = bitcast<u32>(_e5203_);
                                                    let _e5205_ = (_e5204_ & 2139095040u);
                                                    if (_e5205_ == 2139095040u) {
                                                        phi_9503_ = true;
                                                    } else {
                                                        phi_9503_ = (_e5205_ == 0u);
                                                    }
                                                    let _e5209_ = phi_9503_;
                                                    phi_11126_ = _e5191_;
                                                    phi_9510_ = type_20_(bitcast<f32>(select(_e5194_, 0u, _e5199_)), bitcast<f32>(select(_e5204_, 0u, _e5209_)));
                                                }
                                                let _e5214_ = phi_11126_;
                                                let _e5216_ = phi_9510_;
                                                let _e5219_ = (64u + _e140_);
                                                let _e5220_ = (_e5219_ < 320u);
                                                if _e5220_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e5219_] = _e5216_.member;
                                                if _e4750_ {
                                                } else {
                                                    if _e5220_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e5219_] = _e5216_.member_1_;
                                                }
                                                if _e4756_ {
                                                    if (_e140_ < 64u) {
                                                        if (_e4762_ >= 64u) {
                                                            let _e5225_ = (_e4762_ - 64u);
                                                            if (_e5225_ >= _e143_) {
                                                                phi_11153_ = _e5214_;
                                                                phi_10194_ = type_20_(0f, 0f);
                                                            } else {
                                                                let _e5227_ = select(6u, 3u, _e4750_);
                                                                phi_9554_ = 0u;
                                                                phi_9557_ = 0f;
                                                                phi_9559_ = 0f;
                                                                loop {
                                                                    let _e5229_ = phi_9554_;
                                                                    let _e5231_ = phi_9557_;
                                                                    let _e5233_ = phi_9559_;
                                                                    local_58_ = _e5233_;
                                                                    local_59_ = _e5231_;
                                                                    let _e5234_ = (_e5229_ < _e149_);
                                                                    if _e5234_ {
                                                                        let _e5236_ = ((_e123_.z * _e149_) + _e5229_);
                                                                        let _e5237_ = (_e5236_ * 16u);
                                                                        let _e5238_ = (_e5237_ + 12u);
                                                                        let _e5239_ = (_e5238_ < _e130_);
                                                                        if _e5239_ {
                                                                            if _e5239_ {
                                                                            } else {
                                                                                phi_11102_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5242_ = readout_params.member[_e5238_];
                                                                            phi_9582_ = _e5242_;
                                                                        } else {
                                                                            phi_9582_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5244_ = phi_9582_;
                                                                        let _e5246_ = bitcast<u32>(_e5244_.x);
                                                                        let _e5247_ = (_e5246_ & 2139095040u);
                                                                        if (_e5247_ == 2139095040u) {
                                                                            phi_9594_ = true;
                                                                        } else {
                                                                            phi_9594_ = (_e5247_ == 0u);
                                                                        }
                                                                        let _e5251_ = phi_9594_;
                                                                        let _e5253_ = bitcast<f32>(select(_e5246_, 0u, _e5251_));
                                                                        let _e5254_ = (_e5236_ * _e143_);
                                                                        let _e5256_ = ((_e5254_ + _e5225_) * _e5227_);
                                                                        let _e5257_ = (_e5256_ < _e128_);
                                                                        if _e5257_ {
                                                                            if _e5257_ {
                                                                            } else {
                                                                                phi_11102_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5260_ = l4_taps.member[_e5256_];
                                                                            phi_9614_ = _e5260_;
                                                                        } else {
                                                                            phi_9614_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5262_ = phi_9614_;
                                                                        let _e5263_ = (_e5256_ + 1u);
                                                                        let _e5264_ = (_e5263_ < _e128_);
                                                                        if _e5264_ {
                                                                            if _e5264_ {
                                                                            } else {
                                                                                phi_11102_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5267_ = l4_taps.member[_e5263_];
                                                                            phi_9627_ = _e5267_;
                                                                        } else {
                                                                            phi_9627_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5269_ = phi_9627_;
                                                                        let _e5270_ = (_e5256_ + 2u);
                                                                        let _e5271_ = (_e5270_ < _e128_);
                                                                        if _e5271_ {
                                                                            if _e5271_ {
                                                                            } else {
                                                                                phi_11102_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5274_ = l4_taps.member[_e5270_];
                                                                            phi_9640_ = _e5274_;
                                                                        } else {
                                                                            phi_9640_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5276_ = phi_9640_;
                                                                        let _e5277_ = (_e5237_ + 3u);
                                                                        let _e5278_ = (_e5277_ < _e130_);
                                                                        if _e5278_ {
                                                                            if _e5278_ {
                                                                            } else {
                                                                                phi_11102_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5281_ = readout_params.member[_e5277_];
                                                                            phi_9653_ = _e5281_;
                                                                        } else {
                                                                            phi_9653_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5283_ = phi_9653_;
                                                                        let _e5284_ = (_e5237_ + 4u);
                                                                        let _e5285_ = (_e5284_ < _e130_);
                                                                        if _e5285_ {
                                                                            if _e5285_ {
                                                                            } else {
                                                                                phi_11102_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5288_ = readout_params.member[_e5284_];
                                                                            phi_9666_ = _e5288_;
                                                                        } else {
                                                                            phi_9666_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5290_ = phi_9666_;
                                                                        let _e5291_ = (_e5237_ + 5u);
                                                                        let _e5292_ = (_e5291_ < _e130_);
                                                                        if _e5292_ {
                                                                            if _e5292_ {
                                                                            } else {
                                                                                phi_11102_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5295_ = readout_params.member[_e5291_];
                                                                            phi_9679_ = _e5295_;
                                                                        } else {
                                                                            phi_9679_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5297_ = phi_9679_;
                                                                        let _e5345_ = (_e5225_ >= _e4755_);
                                                                        if _e5345_ {
                                                                            let _e5348_ = ((_e5254_ + (_e5225_ - _e4755_)) * _e5227_);
                                                                            let _e5349_ = (_e5348_ < _e126_);
                                                                            if _e5349_ {
                                                                                if _e5349_ {
                                                                                } else {
                                                                                    phi_11102_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5352_ = l2_taps.member[_e5348_];
                                                                                phi_9746_ = _e5352_;
                                                                            } else {
                                                                                phi_9746_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5354_ = phi_9746_;
                                                                            let _e5355_ = (_e5348_ + 1u);
                                                                            let _e5356_ = (_e5355_ < _e126_);
                                                                            if _e5356_ {
                                                                                if _e5356_ {
                                                                                } else {
                                                                                    phi_11102_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5359_ = l2_taps.member[_e5355_];
                                                                                phi_9759_ = _e5359_;
                                                                            } else {
                                                                                phi_9759_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5361_ = phi_9759_;
                                                                            let _e5362_ = (_e5348_ + 2u);
                                                                            let _e5363_ = (_e5362_ < _e126_);
                                                                            if _e5363_ {
                                                                                if _e5363_ {
                                                                                } else {
                                                                                    phi_11102_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5366_ = l2_taps.member[_e5362_];
                                                                                phi_9772_ = _e5366_;
                                                                            } else {
                                                                                phi_9772_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5368_ = phi_9772_;
                                                                            let _e5369_ = (_e5237_ < _e130_);
                                                                            if _e5369_ {
                                                                                if _e5369_ {
                                                                                } else {
                                                                                    phi_11102_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5372_ = readout_params.member[_e5237_];
                                                                                phi_9784_ = _e5372_;
                                                                            } else {
                                                                                phi_9784_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5374_ = phi_9784_;
                                                                            let _e5375_ = (_e5237_ + 1u);
                                                                            let _e5376_ = (_e5375_ < _e130_);
                                                                            if _e5376_ {
                                                                                if _e5376_ {
                                                                                } else {
                                                                                    phi_11102_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5379_ = readout_params.member[_e5375_];
                                                                                phi_9797_ = _e5379_;
                                                                            } else {
                                                                                phi_9797_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5381_ = phi_9797_;
                                                                            let _e5382_ = (_e5237_ + 2u);
                                                                            let _e5383_ = (_e5382_ < _e130_);
                                                                            if _e5383_ {
                                                                                if _e5383_ {
                                                                                } else {
                                                                                    phi_11102_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5386_ = readout_params.member[_e5382_];
                                                                                phi_9810_ = _e5386_;
                                                                            } else {
                                                                                phi_9810_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5388_ = phi_9810_;
                                                                            phi_9858_ = (((((_e5354_.x * _e5374_.x) + (_e5361_.x * _e5381_.x)) + (_e5368_.x * _e5388_.x)) + (((_e5354_.y * _e5374_.y) + (_e5361_.y * _e5381_.y)) + (_e5368_.y * _e5388_.y))) + ((((_e5354_.z * _e5374_.z) + (_e5361_.z * _e5381_.z)) + (_e5368_.z * _e5388_.z)) + (((_e5354_.w * _e5374_.w) + (_e5361_.w * _e5381_.w)) + (_e5368_.w * _e5388_.w))));
                                                                        } else {
                                                                            phi_9858_ = 0f;
                                                                        }
                                                                        let _e5437_ = phi_9858_;
                                                                        let _e5440_ = bitcast<u32>((_e5253_ * (_e5437_ + (((((_e5262_.x * _e5283_.x) + (_e5269_.x * _e5290_.x)) + (_e5276_.x * _e5297_.x)) + (((_e5262_.y * _e5283_.y) + (_e5269_.y * _e5290_.y)) + (_e5276_.y * _e5297_.y))) + ((((_e5262_.z * _e5283_.z) + (_e5269_.z * _e5290_.z)) + (_e5276_.z * _e5297_.z)) + (((_e5262_.w * _e5283_.w) + (_e5269_.w * _e5290_.w)) + (_e5276_.w * _e5297_.w)))))));
                                                                        let _e5441_ = (_e5440_ & 2139095040u);
                                                                        if (_e5441_ == 2139095040u) {
                                                                            phi_9871_ = true;
                                                                        } else {
                                                                            phi_9871_ = (_e5441_ == 0u);
                                                                        }
                                                                        let _e5445_ = phi_9871_;
                                                                        if _e4750_ {
                                                                            phi_10159_ = _e5231_;
                                                                        } else {
                                                                            let _e5449_ = (_e5256_ + 3u);
                                                                            let _e5450_ = (_e5449_ < _e128_);
                                                                            if _e5450_ {
                                                                                if _e5450_ {
                                                                                } else {
                                                                                    phi_11102_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5453_ = l4_taps.member[_e5449_];
                                                                                phi_9893_ = _e5453_;
                                                                            } else {
                                                                                phi_9893_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5455_ = phi_9893_;
                                                                            let _e5456_ = (_e5256_ + 4u);
                                                                            let _e5457_ = (_e5456_ < _e128_);
                                                                            if _e5457_ {
                                                                                if _e5457_ {
                                                                                } else {
                                                                                    phi_11102_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5460_ = l4_taps.member[_e5456_];
                                                                                phi_9906_ = _e5460_;
                                                                            } else {
                                                                                phi_9906_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5462_ = phi_9906_;
                                                                            let _e5463_ = (_e5256_ + 5u);
                                                                            let _e5464_ = (_e5463_ < _e128_);
                                                                            if _e5464_ {
                                                                                if _e5464_ {
                                                                                } else {
                                                                                    phi_11102_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5467_ = l4_taps.member[_e5463_];
                                                                                phi_9919_ = _e5467_;
                                                                            } else {
                                                                                phi_9919_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5469_ = phi_9919_;
                                                                            let _e5470_ = (_e5237_ + 9u);
                                                                            let _e5471_ = (_e5470_ < _e130_);
                                                                            if _e5471_ {
                                                                                if _e5471_ {
                                                                                } else {
                                                                                    phi_11102_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5474_ = readout_params.member[_e5470_];
                                                                                phi_9932_ = _e5474_;
                                                                            } else {
                                                                                phi_9932_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5476_ = phi_9932_;
                                                                            let _e5477_ = (_e5237_ + 10u);
                                                                            let _e5478_ = (_e5477_ < _e130_);
                                                                            if _e5478_ {
                                                                                if _e5478_ {
                                                                                } else {
                                                                                    phi_11102_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5481_ = readout_params.member[_e5477_];
                                                                                phi_9945_ = _e5481_;
                                                                            } else {
                                                                                phi_9945_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5483_ = phi_9945_;
                                                                            let _e5484_ = (_e5237_ + 11u);
                                                                            let _e5485_ = (_e5484_ < _e130_);
                                                                            if _e5485_ {
                                                                                if _e5485_ {
                                                                                } else {
                                                                                    phi_11102_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5488_ = readout_params.member[_e5484_];
                                                                                phi_9958_ = _e5488_;
                                                                            } else {
                                                                                phi_9958_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5490_ = phi_9958_;
                                                                            if _e5345_ {
                                                                                let _e5540_ = ((_e5254_ + (_e5225_ - _e4755_)) * _e5227_);
                                                                                let _e5541_ = (_e5540_ + 3u);
                                                                                let _e5542_ = (_e5541_ < _e126_);
                                                                                if _e5542_ {
                                                                                    if _e5542_ {
                                                                                    } else {
                                                                                        phi_11102_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5545_ = l2_taps.member[_e5541_];
                                                                                    phi_10026_ = _e5545_;
                                                                                } else {
                                                                                    phi_10026_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e5547_ = phi_10026_;
                                                                                let _e5548_ = (_e5540_ + 4u);
                                                                                let _e5549_ = (_e5548_ < _e126_);
                                                                                if _e5549_ {
                                                                                    if _e5549_ {
                                                                                    } else {
                                                                                        phi_11102_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5552_ = l2_taps.member[_e5548_];
                                                                                    phi_10039_ = _e5552_;
                                                                                } else {
                                                                                    phi_10039_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e5554_ = phi_10039_;
                                                                                let _e5555_ = (_e5540_ + 5u);
                                                                                let _e5556_ = (_e5555_ < _e126_);
                                                                                if _e5556_ {
                                                                                    if _e5556_ {
                                                                                    } else {
                                                                                        phi_11102_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5559_ = l2_taps.member[_e5555_];
                                                                                    phi_10052_ = _e5559_;
                                                                                } else {
                                                                                    phi_10052_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e5561_ = phi_10052_;
                                                                                let _e5562_ = (_e5237_ + 6u);
                                                                                let _e5563_ = (_e5562_ < _e130_);
                                                                                if _e5563_ {
                                                                                    if _e5563_ {
                                                                                    } else {
                                                                                        phi_11102_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5566_ = readout_params.member[_e5562_];
                                                                                    phi_10065_ = _e5566_;
                                                                                } else {
                                                                                    phi_10065_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e5568_ = phi_10065_;
                                                                                let _e5569_ = (_e5237_ + 7u);
                                                                                let _e5570_ = (_e5569_ < _e130_);
                                                                                if _e5570_ {
                                                                                    if _e5570_ {
                                                                                    } else {
                                                                                        phi_11102_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5573_ = readout_params.member[_e5569_];
                                                                                    phi_10078_ = _e5573_;
                                                                                } else {
                                                                                    phi_10078_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e5575_ = phi_10078_;
                                                                                let _e5576_ = (_e5237_ + 8u);
                                                                                let _e5577_ = (_e5576_ < _e130_);
                                                                                if _e5577_ {
                                                                                    if _e5577_ {
                                                                                    } else {
                                                                                        phi_11102_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5580_ = readout_params.member[_e5576_];
                                                                                    phi_10091_ = _e5580_;
                                                                                } else {
                                                                                    phi_10091_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e5582_ = phi_10091_;
                                                                                phi_10139_ = (((((_e5547_.x * _e5568_.x) + (_e5554_.x * _e5575_.x)) + (_e5561_.x * _e5582_.x)) + (((_e5547_.y * _e5568_.y) + (_e5554_.y * _e5575_.y)) + (_e5561_.y * _e5582_.y))) + ((((_e5547_.z * _e5568_.z) + (_e5554_.z * _e5575_.z)) + (_e5561_.z * _e5582_.z)) + (((_e5547_.w * _e5568_.w) + (_e5554_.w * _e5575_.w)) + (_e5561_.w * _e5582_.w))));
                                                                            } else {
                                                                                phi_10139_ = 0f;
                                                                            }
                                                                            let _e5631_ = phi_10139_;
                                                                            let _e5634_ = bitcast<u32>((_e5253_ * (_e5631_ + (((((_e5455_.x * _e5476_.x) + (_e5462_.x * _e5483_.x)) + (_e5469_.x * _e5490_.x)) + (((_e5455_.y * _e5476_.y) + (_e5462_.y * _e5483_.y)) + (_e5469_.y * _e5490_.y))) + ((((_e5455_.z * _e5476_.z) + (_e5462_.z * _e5483_.z)) + (_e5469_.z * _e5490_.z)) + (((_e5455_.w * _e5476_.w) + (_e5462_.w * _e5483_.w)) + (_e5469_.w * _e5490_.w)))))));
                                                                            let _e5635_ = (_e5634_ & 2139095040u);
                                                                            if (_e5635_ == 2139095040u) {
                                                                                phi_10152_ = true;
                                                                            } else {
                                                                                phi_10152_ = (_e5635_ == 0u);
                                                                            }
                                                                            let _e5639_ = phi_10152_;
                                                                            phi_10159_ = (_e5231_ + bitcast<f32>(select(_e5634_, 0u, _e5639_)));
                                                                        }
                                                                        let _e5644_ = phi_10159_;
                                                                        phi_9555_ = (_e5229_ + 1u);
                                                                        phi_9558_ = _e5644_;
                                                                        phi_9560_ = (_e5233_ + bitcast<f32>(select(_e5440_, 0u, _e5445_)));
                                                                    } else {
                                                                        phi_9555_ = u32();
                                                                        phi_9558_ = f32();
                                                                        phi_9560_ = f32();
                                                                    }
                                                                    let _e5647_ = phi_9555_;
                                                                    let _e5649_ = phi_9558_;
                                                                    let _e5651_ = phi_9560_;
                                                                    phi_9554_ = _e5647_;
                                                                    phi_9557_ = _e5649_;
                                                                    phi_9559_ = _e5651_;
                                                                    phi_11102_ = _e5214_;
                                                                    if !(_e5234_) {
                                                                        break;
                                                                    }
                                                                }
                                                                let _e5654_ = phi_11102_;
                                                                if _e5654_ {
                                                                    break;
                                                                }
                                                                let _e5656_ = local_58_;
                                                                let _e5657_ = bitcast<u32>(_e5656_);
                                                                let _e5658_ = (_e5657_ & 2139095040u);
                                                                if (_e5658_ == 2139095040u) {
                                                                    phi_10171_ = true;
                                                                } else {
                                                                    phi_10171_ = (_e5658_ == 0u);
                                                                }
                                                                let _e5662_ = phi_10171_;
                                                                let _e5666_ = local_59_;
                                                                let _e5667_ = bitcast<u32>(_e5666_);
                                                                let _e5668_ = (_e5667_ & 2139095040u);
                                                                if (_e5668_ == 2139095040u) {
                                                                    phi_10187_ = true;
                                                                } else {
                                                                    phi_10187_ = (_e5668_ == 0u);
                                                                }
                                                                let _e5672_ = phi_10187_;
                                                                phi_11153_ = _e5654_;
                                                                phi_10194_ = type_20_(bitcast<f32>(select(_e5657_, 0u, _e5662_)), bitcast<f32>(select(_e5667_, 0u, _e5672_)));
                                                            }
                                                            let _e5677_ = phi_11153_;
                                                            let _e5679_ = phi_10194_;
                                                            phi_11152_ = _e5677_;
                                                            phi_10199_ = _e5679_;
                                                        } else {
                                                            phi_11152_ = _e5214_;
                                                            phi_10199_ = type_20_(0f, 0f);
                                                        }
                                                        let _e5681_ = phi_11152_;
                                                        let _e5683_ = phi_10199_;
                                                        let _e5686_ = (_e140_ < 320u);
                                                        if _e5686_ {
                                                        } else {
                                                            break;
                                                        }
                                                        buf_l[_e140_] = _e5683_.member;
                                                        if _e4750_ {
                                                        } else {
                                                            if _e5686_ {
                                                            } else {
                                                                break;
                                                            }
                                                            buf_r[_e140_] = _e5683_.member_1_;
                                                        }
                                                        phi_11150_ = _e5681_;
                                                    } else {
                                                        phi_11150_ = _e5214_;
                                                    }
                                                    let _e5690_ = phi_11150_;
                                                    phi_11149_ = _e5690_;
                                                } else {
                                                    phi_11149_ = _e5214_;
                                                }
                                                let _e5692_ = phi_11149_;
                                                workgroupBarrier();
                                                if _e4756_ {
                                                    if (_e140_ < 128u) {
                                                        let _e5696_ = ((_e4759_ >> bitcast<u32>(1i)) + _e140_);
                                                        if (_e5696_ < _e146_) {
                                                            let _e5699_ = (_e140_ << bitcast<u32>(1i));
                                                            let _e5700_ = (64u + _e5699_);
                                                            let _e5701_ = (_e4753_ == 1u);
                                                            if _e5701_ {
                                                                local_3_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                let _e5702_ = (_e5699_ + 49u);
                                                                if (_e5702_ < 320u) {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e5705_ = buf_l[_e5702_];
                                                                let _e5708_ = local_3_[0];
                                                                if (_e5700_ < 320u) {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e5711_ = buf_l[_e5700_];
                                                                let _e5712_ = (_e5699_ + 34u);
                                                                if (_e5712_ < 320u) {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e5715_ = buf_l[_e5712_];
                                                                phi_10266_ = 1u;
                                                                phi_10269_ = ((0.5f * _e5705_) + (_e5708_ * (_e5711_ + _e5715_)));
                                                                loop {
                                                                    let _e5720_ = phi_10266_;
                                                                    let _e5722_ = phi_10269_;
                                                                    local_60_ = _e5722_;
                                                                    let _e5723_ = (_e5720_ < 8u);
                                                                    if _e5723_ {
                                                                        if _e5723_ {
                                                                        } else {
                                                                            phi_11161_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5725_ = local_3_[_e5720_];
                                                                        let _e5726_ = (2u * _e5720_);
                                                                        let _e5727_ = (_e5700_ - _e5726_);
                                                                        if (_e5727_ < 320u) {
                                                                        } else {
                                                                            phi_11161_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5730_ = buf_l[_e5727_];
                                                                        let _e5732_ = (_e5700_ - (30u - _e5726_));
                                                                        if (_e5732_ < 320u) {
                                                                        } else {
                                                                            phi_11161_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5735_ = buf_l[_e5732_];
                                                                        phi_10267_ = (_e5720_ + 1u);
                                                                        phi_10270_ = (_e5722_ + (_e5725_ * (_e5730_ + _e5735_)));
                                                                    } else {
                                                                        phi_10267_ = u32();
                                                                        phi_10270_ = f32();
                                                                    }
                                                                    let _e5741_ = phi_10267_;
                                                                    let _e5743_ = phi_10270_;
                                                                    phi_10266_ = _e5741_;
                                                                    phi_10269_ = _e5743_;
                                                                    phi_11161_ = _e5692_;
                                                                    if !(_e5723_) {
                                                                        break;
                                                                    }
                                                                }
                                                                let _e5746_ = phi_11161_;
                                                                if _e5746_ {
                                                                    break;
                                                                }
                                                                let _e5748_ = local_60_;
                                                                let _e5749_ = bitcast<u32>(_e5748_);
                                                                let _e5750_ = (_e5749_ & 2139095040u);
                                                                if (_e5750_ == 2139095040u) {
                                                                    phi_10317_ = true;
                                                                } else {
                                                                    phi_10317_ = (_e5750_ == 0u);
                                                                }
                                                                let _e5754_ = phi_10317_;
                                                                phi_11167_ = _e5746_;
                                                                phi_10530_ = bitcast<f32>(select(_e5749_, 0u, _e5754_));
                                                            } else {
                                                                if (_e4753_ == 2u) {
                                                                    local_4_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                    let _e5758_ = (_e5699_ + 33u);
                                                                    if (_e5758_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e5761_ = buf_l[_e5758_];
                                                                    let _e5764_ = local_4_[0];
                                                                    if (_e5700_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e5767_ = buf_l[_e5700_];
                                                                    let _e5768_ = (_e5699_ + 2u);
                                                                    if (_e5768_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e5771_ = buf_l[_e5768_];
                                                                    phi_10357_ = 1u;
                                                                    phi_10360_ = ((0.5f * _e5761_) + (_e5764_ * (_e5767_ + _e5771_)));
                                                                    loop {
                                                                        let _e5776_ = phi_10357_;
                                                                        let _e5778_ = phi_10360_;
                                                                        local_61_ = _e5778_;
                                                                        let _e5779_ = (_e5776_ < 16u);
                                                                        if _e5779_ {
                                                                            if _e5779_ {
                                                                            } else {
                                                                                phi_11158_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5781_ = local_4_[_e5776_];
                                                                            let _e5782_ = (2u * _e5776_);
                                                                            let _e5783_ = (_e5700_ - _e5782_);
                                                                            if (_e5783_ < 320u) {
                                                                            } else {
                                                                                phi_11158_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5786_ = buf_l[_e5783_];
                                                                            let _e5788_ = (_e5700_ - (62u - _e5782_));
                                                                            if (_e5788_ < 320u) {
                                                                            } else {
                                                                                phi_11158_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5791_ = buf_l[_e5788_];
                                                                            phi_10358_ = (_e5776_ + 1u);
                                                                            phi_10361_ = (_e5778_ + (_e5781_ * (_e5786_ + _e5791_)));
                                                                        } else {
                                                                            phi_10358_ = u32();
                                                                            phi_10361_ = f32();
                                                                        }
                                                                        let _e5797_ = phi_10358_;
                                                                        let _e5799_ = phi_10361_;
                                                                        phi_10357_ = _e5797_;
                                                                        phi_10360_ = _e5799_;
                                                                        phi_11158_ = _e5692_;
                                                                        if !(_e5779_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e5802_ = phi_11158_;
                                                                    if _e5802_ {
                                                                        break;
                                                                    }
                                                                    let _e5804_ = local_61_;
                                                                    let _e5805_ = bitcast<u32>(_e5804_);
                                                                    let _e5806_ = (_e5805_ & 2139095040u);
                                                                    if (_e5806_ == 2139095040u) {
                                                                        phi_10408_ = true;
                                                                    } else {
                                                                        phi_10408_ = (_e5806_ == 0u);
                                                                    }
                                                                    let _e5810_ = phi_10408_;
                                                                    phi_11170_ = _e5802_;
                                                                    phi_10529_ = bitcast<f32>(select(_e5805_, 0u, _e5810_));
                                                                } else {
                                                                    if _e4754_ {
                                                                        local_5_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                        let _e5813_ = (_e5699_ + 53u);
                                                                        if (_e5813_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e5816_ = buf_l[_e5813_];
                                                                        let _e5819_ = local_5_[0];
                                                                        if (_e5700_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e5822_ = buf_l[_e5700_];
                                                                        let _e5823_ = (_e5699_ + 42u);
                                                                        if (_e5823_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e5826_ = buf_l[_e5823_];
                                                                        phi_10448_ = 1u;
                                                                        phi_10451_ = ((0.5f * _e5816_) + (_e5819_ * (_e5822_ + _e5826_)));
                                                                        loop {
                                                                            let _e5831_ = phi_10448_;
                                                                            let _e5833_ = phi_10451_;
                                                                            local_62_ = _e5833_;
                                                                            let _e5834_ = (_e5831_ < 6u);
                                                                            if _e5834_ {
                                                                                if _e5834_ {
                                                                                } else {
                                                                                    phi_11146_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5836_ = local_5_[_e5831_];
                                                                                let _e5837_ = (2u * _e5831_);
                                                                                let _e5838_ = (_e5700_ - _e5837_);
                                                                                if (_e5838_ < 320u) {
                                                                                } else {
                                                                                    phi_11146_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5841_ = buf_l[_e5838_];
                                                                                let _e5843_ = (_e5700_ - (22u - _e5837_));
                                                                                if (_e5843_ < 320u) {
                                                                                } else {
                                                                                    phi_11146_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5846_ = buf_l[_e5843_];
                                                                                phi_10449_ = (_e5831_ + 1u);
                                                                                phi_10452_ = (_e5833_ + (_e5836_ * (_e5841_ + _e5846_)));
                                                                            } else {
                                                                                phi_10449_ = u32();
                                                                                phi_10452_ = f32();
                                                                            }
                                                                            let _e5852_ = phi_10449_;
                                                                            let _e5854_ = phi_10452_;
                                                                            phi_10448_ = _e5852_;
                                                                            phi_10451_ = _e5854_;
                                                                            phi_11146_ = _e5692_;
                                                                            if !(_e5834_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e5857_ = phi_11146_;
                                                                        if _e5857_ {
                                                                            break;
                                                                        }
                                                                        let _e5859_ = local_62_;
                                                                        let _e5860_ = bitcast<u32>(_e5859_);
                                                                        let _e5861_ = (_e5860_ & 2139095040u);
                                                                        if (_e5861_ == 2139095040u) {
                                                                            phi_10499_ = true;
                                                                        } else {
                                                                            phi_10499_ = (_e5861_ == 0u);
                                                                        }
                                                                        let _e5865_ = phi_10499_;
                                                                        phi_11173_ = _e5857_;
                                                                        phi_10528_ = bitcast<f32>(select(_e5860_, 0u, _e5865_));
                                                                    } else {
                                                                        if (_e5700_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e5870_ = buf_l[_e5700_];
                                                                        let _e5871_ = bitcast<u32>(_e5870_);
                                                                        let _e5872_ = (_e5871_ & 2139095040u);
                                                                        if (_e5872_ == 2139095040u) {
                                                                            phi_10522_ = true;
                                                                        } else {
                                                                            phi_10522_ = (_e5872_ == 0u);
                                                                        }
                                                                        let _e5876_ = phi_10522_;
                                                                        phi_11173_ = _e5692_;
                                                                        phi_10528_ = bitcast<f32>(select(_e5871_, 0u, _e5876_));
                                                                    }
                                                                    let _e5880_ = phi_11173_;
                                                                    let _e5882_ = phi_10528_;
                                                                    phi_11170_ = _e5880_;
                                                                    phi_10529_ = _e5882_;
                                                                }
                                                                let _e5884_ = phi_11170_;
                                                                let _e5886_ = phi_10529_;
                                                                phi_11167_ = _e5884_;
                                                                phi_10530_ = _e5886_;
                                                            }
                                                            let _e5888_ = phi_11167_;
                                                            let _e5890_ = phi_10530_;
                                                            if _e4750_ {
                                                                let _e5892_ = ((_e123_.z * _e146_) + _e5696_);
                                                                let _e5893_ = (_e5892_ < _e134_);
                                                                if _e5893_ {
                                                                    if _e5893_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e5892_] = _e5890_;
                                                                }
                                                            } else {
                                                                if _e5701_ {
                                                                    local = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                    let _e5896_ = (_e5699_ + 49u);
                                                                    if (_e5896_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e5899_ = buf_r[_e5896_];
                                                                    let _e5902_ = local[0];
                                                                    if (_e5700_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e5905_ = buf_r[_e5700_];
                                                                    let _e5906_ = (_e5699_ + 34u);
                                                                    if (_e5906_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e5909_ = buf_r[_e5906_];
                                                                    phi_10580_ = 1u;
                                                                    phi_10583_ = ((0.5f * _e5899_) + (_e5902_ * (_e5905_ + _e5909_)));
                                                                    loop {
                                                                        let _e5914_ = phi_10580_;
                                                                        let _e5916_ = phi_10583_;
                                                                        local_63_ = _e5916_;
                                                                        let _e5917_ = (_e5914_ < 8u);
                                                                        if _e5917_ {
                                                                            if _e5917_ {
                                                                            } else {
                                                                                phi_11181_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5919_ = local[_e5914_];
                                                                            let _e5920_ = (2u * _e5914_);
                                                                            let _e5921_ = (_e5700_ - _e5920_);
                                                                            if (_e5921_ < 320u) {
                                                                            } else {
                                                                                phi_11181_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5924_ = buf_r[_e5921_];
                                                                            let _e5926_ = (_e5700_ - (30u - _e5920_));
                                                                            if (_e5926_ < 320u) {
                                                                            } else {
                                                                                phi_11181_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5929_ = buf_r[_e5926_];
                                                                            phi_10581_ = (_e5914_ + 1u);
                                                                            phi_10584_ = (_e5916_ + (_e5919_ * (_e5924_ + _e5929_)));
                                                                        } else {
                                                                            phi_10581_ = u32();
                                                                            phi_10584_ = f32();
                                                                        }
                                                                        let _e5935_ = phi_10581_;
                                                                        let _e5937_ = phi_10584_;
                                                                        phi_10580_ = _e5935_;
                                                                        phi_10583_ = _e5937_;
                                                                        phi_11181_ = _e5888_;
                                                                        if !(_e5917_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e5940_ = phi_11181_;
                                                                    if _e5940_ {
                                                                        break;
                                                                    }
                                                                    let _e5942_ = local_63_;
                                                                    let _e5943_ = bitcast<u32>(_e5942_);
                                                                    let _e5944_ = (_e5943_ & 2139095040u);
                                                                    if (_e5944_ == 2139095040u) {
                                                                        phi_10631_ = true;
                                                                    } else {
                                                                        phi_10631_ = (_e5944_ == 0u);
                                                                    }
                                                                    let _e5948_ = phi_10631_;
                                                                    phi_10844_ = bitcast<f32>(select(_e5943_, 0u, _e5948_));
                                                                } else {
                                                                    if (_e4753_ == 2u) {
                                                                        local_1_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                        let _e5952_ = (_e5699_ + 33u);
                                                                        if (_e5952_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e5955_ = buf_r[_e5952_];
                                                                        let _e5958_ = local_1_[0];
                                                                        if (_e5700_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e5961_ = buf_r[_e5700_];
                                                                        let _e5962_ = (_e5699_ + 2u);
                                                                        if (_e5962_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e5965_ = buf_r[_e5962_];
                                                                        phi_10671_ = 1u;
                                                                        phi_10674_ = ((0.5f * _e5955_) + (_e5958_ * (_e5961_ + _e5965_)));
                                                                        loop {
                                                                            let _e5970_ = phi_10671_;
                                                                            let _e5972_ = phi_10674_;
                                                                            local_64_ = _e5972_;
                                                                            let _e5973_ = (_e5970_ < 16u);
                                                                            if _e5973_ {
                                                                                if _e5973_ {
                                                                                } else {
                                                                                    phi_11178_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5975_ = local_1_[_e5970_];
                                                                                let _e5976_ = (2u * _e5970_);
                                                                                let _e5977_ = (_e5700_ - _e5976_);
                                                                                if (_e5977_ < 320u) {
                                                                                } else {
                                                                                    phi_11178_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5980_ = buf_r[_e5977_];
                                                                                let _e5982_ = (_e5700_ - (62u - _e5976_));
                                                                                if (_e5982_ < 320u) {
                                                                                } else {
                                                                                    phi_11178_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5985_ = buf_r[_e5982_];
                                                                                phi_10672_ = (_e5970_ + 1u);
                                                                                phi_10675_ = (_e5972_ + (_e5975_ * (_e5980_ + _e5985_)));
                                                                            } else {
                                                                                phi_10672_ = u32();
                                                                                phi_10675_ = f32();
                                                                            }
                                                                            let _e5991_ = phi_10672_;
                                                                            let _e5993_ = phi_10675_;
                                                                            phi_10671_ = _e5991_;
                                                                            phi_10674_ = _e5993_;
                                                                            phi_11178_ = _e5888_;
                                                                            if !(_e5973_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e5996_ = phi_11178_;
                                                                        if _e5996_ {
                                                                            break;
                                                                        }
                                                                        let _e5998_ = local_64_;
                                                                        let _e5999_ = bitcast<u32>(_e5998_);
                                                                        let _e6000_ = (_e5999_ & 2139095040u);
                                                                        if (_e6000_ == 2139095040u) {
                                                                            phi_10722_ = true;
                                                                        } else {
                                                                            phi_10722_ = (_e6000_ == 0u);
                                                                        }
                                                                        let _e6004_ = phi_10722_;
                                                                        phi_10843_ = bitcast<f32>(select(_e5999_, 0u, _e6004_));
                                                                    } else {
                                                                        if _e4754_ {
                                                                            local_2_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                            let _e6007_ = (_e5699_ + 53u);
                                                                            if (_e6007_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e6010_ = buf_r[_e6007_];
                                                                            let _e6013_ = local_2_[0];
                                                                            if (_e5700_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e6016_ = buf_r[_e5700_];
                                                                            let _e6017_ = (_e5699_ + 42u);
                                                                            if (_e6017_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e6020_ = buf_r[_e6017_];
                                                                            phi_10762_ = 1u;
                                                                            phi_10765_ = ((0.5f * _e6010_) + (_e6013_ * (_e6016_ + _e6020_)));
                                                                            loop {
                                                                                let _e6025_ = phi_10762_;
                                                                                let _e6027_ = phi_10765_;
                                                                                local_65_ = _e6027_;
                                                                                let _e6028_ = (_e6025_ < 6u);
                                                                                if _e6028_ {
                                                                                    if _e6028_ {
                                                                                    } else {
                                                                                        phi_11164_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e6030_ = local_2_[_e6025_];
                                                                                    let _e6031_ = (2u * _e6025_);
                                                                                    let _e6032_ = (_e5700_ - _e6031_);
                                                                                    if (_e6032_ < 320u) {
                                                                                    } else {
                                                                                        phi_11164_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e6035_ = buf_r[_e6032_];
                                                                                    let _e6037_ = (_e5700_ - (22u - _e6031_));
                                                                                    if (_e6037_ < 320u) {
                                                                                    } else {
                                                                                        phi_11164_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e6040_ = buf_r[_e6037_];
                                                                                    phi_10763_ = (_e6025_ + 1u);
                                                                                    phi_10766_ = (_e6027_ + (_e6030_ * (_e6035_ + _e6040_)));
                                                                                } else {
                                                                                    phi_10763_ = u32();
                                                                                    phi_10766_ = f32();
                                                                                }
                                                                                let _e6046_ = phi_10763_;
                                                                                let _e6048_ = phi_10766_;
                                                                                phi_10762_ = _e6046_;
                                                                                phi_10765_ = _e6048_;
                                                                                phi_11164_ = _e5888_;
                                                                                if !(_e6028_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e6051_ = phi_11164_;
                                                                            if _e6051_ {
                                                                                break;
                                                                            }
                                                                            let _e6053_ = local_65_;
                                                                            let _e6054_ = bitcast<u32>(_e6053_);
                                                                            let _e6055_ = (_e6054_ & 2139095040u);
                                                                            if (_e6055_ == 2139095040u) {
                                                                                phi_10813_ = true;
                                                                            } else {
                                                                                phi_10813_ = (_e6055_ == 0u);
                                                                            }
                                                                            let _e6059_ = phi_10813_;
                                                                            phi_10842_ = bitcast<f32>(select(_e6054_, 0u, _e6059_));
                                                                        } else {
                                                                            if (_e5700_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e6064_ = buf_r[_e5700_];
                                                                            let _e6065_ = bitcast<u32>(_e6064_);
                                                                            let _e6066_ = (_e6065_ & 2139095040u);
                                                                            if (_e6066_ == 2139095040u) {
                                                                                phi_10836_ = true;
                                                                            } else {
                                                                                phi_10836_ = (_e6066_ == 0u);
                                                                            }
                                                                            let _e6070_ = phi_10836_;
                                                                            phi_10842_ = bitcast<f32>(select(_e6065_, 0u, _e6070_));
                                                                        }
                                                                        let _e6074_ = phi_10842_;
                                                                        phi_10843_ = _e6074_;
                                                                    }
                                                                    let _e6076_ = phi_10843_;
                                                                    phi_10844_ = _e6076_;
                                                                }
                                                                let _e6078_ = phi_10844_;
                                                                let _e6081_ = (((_e123_.z * _e146_) + _e5696_) * 2u);
                                                                let _e6082_ = (_e6081_ < _e134_);
                                                                if _e6082_ {
                                                                    if _e6082_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e6081_] = _e5890_;
                                                                }
                                                                let _e6085_ = (_e6081_ + 1u);
                                                                let _e6086_ = (_e6085_ < _e134_);
                                                                if _e6086_ {
                                                                    if _e6086_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e6085_] = _e6078_;
                                                                }
                                                            }
                                                        }
                                                    }
                                                } else {
                                                    if (_e4762_ < _e146_) {
                                                        if _e5220_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e6090_ = buf_l[_e5219_];
                                                        if _e4750_ {
                                                            let _e6092_ = ((_e123_.z * _e146_) + _e4762_);
                                                            let _e6093_ = (_e6092_ < _e134_);
                                                            if _e6093_ {
                                                                if _e6093_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                primary_out.member[_e6092_] = _e6090_;
                                                            }
                                                        } else {
                                                            if _e5220_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e6097_ = buf_r[_e5219_];
                                                            let _e6100_ = (((_e123_.z * _e146_) + _e4762_) * 2u);
                                                            let _e6101_ = (_e6100_ < _e134_);
                                                            if _e6101_ {
                                                                if _e6101_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                primary_out.member[_e6100_] = _e6090_;
                                                            }
                                                            let _e6104_ = (_e6100_ + 1u);
                                                            let _e6105_ = (_e6104_ < _e134_);
                                                            if _e6105_ {
                                                                if _e6105_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                primary_out.member[_e6104_] = _e6097_;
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
fn readout_downsample_256(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>) {
    wg_id_1_ = wg_id;
    local_id_1_ = local_id;
    function_();
    return;
}
