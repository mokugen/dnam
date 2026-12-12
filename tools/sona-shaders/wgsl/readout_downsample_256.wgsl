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
    var phi_11914_: bool;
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
    var phi_11964_: bool;
    var local_32_: f32;
    var phi_855_: bool;
    var phi_895_: u32;
    var phi_898_: f32;
    var phi_896_: u32;
    var phi_899_: f32;
    var phi_11961_: bool;
    var local_33_: f32;
    var phi_946_: bool;
    var phi_986_: u32;
    var phi_989_: f32;
    var phi_987_: u32;
    var phi_990_: f32;
    var phi_11904_: bool;
    var local_34_: f32;
    var phi_1037_: bool;
    var phi_1060_: bool;
    var phi_11977_: bool;
    var phi_1066_: f32;
    var phi_11974_: bool;
    var phi_1067_: f32;
    var phi_11971_: bool;
    var phi_1068_: f32;
    var phi_1119_: u32;
    var phi_1122_: f32;
    var phi_1120_: u32;
    var phi_1123_: f32;
    var phi_11985_: bool;
    var local_35_: f32;
    var phi_1170_: bool;
    var phi_1210_: u32;
    var phi_1213_: f32;
    var phi_1211_: u32;
    var phi_1214_: f32;
    var phi_11982_: bool;
    var local_36_: f32;
    var phi_1261_: bool;
    var phi_1301_: u32;
    var phi_1304_: f32;
    var phi_1302_: u32;
    var phi_1305_: f32;
    var phi_11967_: bool;
    var local_37_: f32;
    var phi_1352_: bool;
    var phi_1375_: bool;
    var phi_12001_: bool;
    var phi_1381_: f32;
    var phi_11998_: bool;
    var phi_1382_: f32;
    var phi_11995_: bool;
    var phi_1383_: f32;
    var phi_11993_: bool;
    var phi_11992_: bool;
    var phi_11991_: bool;
    var phi_11990_: bool;
    var phi_11989_: bool;
    var phi_259_: u32;
    var phi_11988_: bool;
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
    var phi_11881_: bool;
    var local_38_: f32;
    var phi_1714_: bool;
    var phi_1754_: u32;
    var phi_1757_: f32;
    var phi_1755_: u32;
    var phi_1758_: f32;
    var phi_11878_: bool;
    var local_39_: f32;
    var phi_1805_: bool;
    var phi_1845_: u32;
    var phi_1848_: f32;
    var phi_1846_: u32;
    var phi_1849_: f32;
    var phi_11856_: bool;
    var local_40_: f32;
    var phi_1896_: bool;
    var phi_1919_: bool;
    var phi_11893_: bool;
    var phi_1925_: f32;
    var phi_11890_: bool;
    var phi_1926_: f32;
    var phi_11887_: bool;
    var phi_1927_: f32;
    var phi_1965_: u32;
    var phi_1968_: f32;
    var phi_1966_: u32;
    var phi_1969_: f32;
    var phi_11901_: bool;
    var local_41_: f32;
    var phi_2016_: bool;
    var phi_2056_: u32;
    var phi_2059_: f32;
    var phi_2057_: u32;
    var phi_2060_: f32;
    var phi_11898_: bool;
    var local_42_: f32;
    var phi_2107_: bool;
    var phi_2147_: u32;
    var phi_2150_: f32;
    var phi_2148_: u32;
    var phi_2151_: f32;
    var phi_11884_: bool;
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
    var phi_2516_: vec4<f32>;
    var phi_2517_: vec4<f32>;
    var phi_2529_: bool;
    var phi_2556_: bool;
    var phi_2562_: f32;
    var phi_2601_: bool;
    var phi_2607_: f32;
    var phi_2638_: bool;
    var phi_2647_: u32;
    var phi_2650_: f32;
    var phi_2648_: u32;
    var phi_2651_: f32;
    var phi_11285_: bool;
    var local_44_: f32;
    var phi_2696_: bool;
    var phi_11297_: bool;
    var phi_2702_: f32;
    var phi_2731_: bool;
    var phi_2740_: u32;
    var phi_2743_: f32;
    var phi_2741_: u32;
    var phi_2744_: f32;
    var phi_11282_: bool;
    var local_45_: f32;
    var phi_2789_: bool;
    var phi_11303_: bool;
    var phi_2795_: f32;
    var phi_2824_: bool;
    var phi_2833_: u32;
    var phi_2836_: f32;
    var phi_2834_: u32;
    var phi_2837_: f32;
    var phi_11261_: bool;
    var local_46_: f32;
    var phi_2882_: bool;
    var phi_11309_: bool;
    var phi_2888_: f32;
    var phi_11308_: bool;
    var phi_2889_: f32;
    var phi_11302_: bool;
    var phi_2890_: f32;
    var phi_11296_: bool;
    var phi_2891_: f32;
    var phi_11292_: bool;
    var phi_2892_: f32;
    var phi_11291_: bool;
    var phi_2893_: f32;
    var phi_2926_: bool;
    var phi_2932_: f32;
    var phi_2963_: bool;
    var phi_2972_: u32;
    var phi_2975_: f32;
    var phi_2973_: u32;
    var phi_2976_: f32;
    var phi_11317_: bool;
    var local_47_: f32;
    var phi_3021_: bool;
    var phi_11331_: bool;
    var phi_3027_: f32;
    var phi_3056_: bool;
    var phi_3065_: u32;
    var phi_3068_: f32;
    var phi_3066_: u32;
    var phi_3069_: f32;
    var phi_11314_: bool;
    var local_48_: f32;
    var phi_3114_: bool;
    var phi_11337_: bool;
    var phi_3120_: f32;
    var phi_3149_: bool;
    var phi_3158_: u32;
    var phi_3161_: f32;
    var phi_3159_: u32;
    var phi_3162_: f32;
    var phi_11288_: bool;
    var local_49_: f32;
    var phi_3207_: bool;
    var phi_11343_: bool;
    var phi_3213_: f32;
    var phi_11342_: bool;
    var phi_3214_: f32;
    var phi_11336_: bool;
    var phi_3215_: f32;
    var phi_11330_: bool;
    var phi_3216_: f32;
    var phi_11326_: bool;
    var phi_3217_: f32;
    var phi_11325_: bool;
    var phi_3218_: f32;
    var phi_11324_: bool;
    var phi_3219_: f32;
    var phi_3260_: bool;
    var phi_3266_: f32;
    var phi_3297_: bool;
    var phi_3306_: u32;
    var phi_3309_: f32;
    var phi_3307_: u32;
    var phi_3310_: f32;
    var phi_11351_: bool;
    var local_50_: f32;
    var phi_3355_: bool;
    var phi_11365_: bool;
    var phi_3361_: f32;
    var phi_3390_: bool;
    var phi_3399_: u32;
    var phi_3402_: f32;
    var phi_3400_: u32;
    var phi_3403_: f32;
    var phi_11348_: bool;
    var local_51_: f32;
    var phi_3448_: bool;
    var phi_11371_: bool;
    var phi_3454_: f32;
    var phi_3483_: bool;
    var phi_3492_: u32;
    var phi_3495_: f32;
    var phi_3493_: u32;
    var phi_3496_: f32;
    var phi_11320_: bool;
    var local_52_: f32;
    var phi_3541_: bool;
    var phi_11377_: bool;
    var phi_3547_: f32;
    var phi_11376_: bool;
    var phi_3548_: f32;
    var phi_11370_: bool;
    var phi_3549_: f32;
    var phi_11364_: bool;
    var phi_3550_: f32;
    var phi_11360_: bool;
    var phi_3551_: f32;
    var phi_11359_: bool;
    var phi_3552_: f32;
    var phi_11358_: bool;
    var phi_3554_: f32;
    var phi_3555_: bool;
    var phi_3598_: bool;
    var phi_3604_: f32;
    var phi_3635_: bool;
    var phi_3644_: u32;
    var phi_3647_: f32;
    var phi_3645_: u32;
    var phi_3648_: f32;
    var phi_11385_: bool;
    var local_53_: f32;
    var phi_3693_: bool;
    var phi_11464_: bool;
    var phi_3699_: f32;
    var phi_3728_: bool;
    var phi_3737_: u32;
    var phi_3740_: f32;
    var phi_3738_: u32;
    var phi_3741_: f32;
    var phi_11382_: bool;
    var local_54_: f32;
    var phi_3786_: bool;
    var phi_11470_: bool;
    var phi_3792_: f32;
    var phi_3821_: bool;
    var phi_3830_: u32;
    var phi_3833_: f32;
    var phi_3831_: u32;
    var phi_3834_: f32;
    var phi_11354_: bool;
    var local_55_: f32;
    var phi_3879_: bool;
    var phi_11476_: bool;
    var phi_3885_: f32;
    var phi_11475_: bool;
    var phi_3886_: f32;
    var phi_11469_: bool;
    var phi_3887_: f32;
    var phi_11463_: bool;
    var phi_3888_: f32;
    var phi_11459_: bool;
    var phi_3889_: f32;
    var phi_11458_: bool;
    var phi_3890_: f32;
    var phi_11457_: bool;
    var phi_3892_: f32;
    var phi_3893_: bool;
    var phi_11456_: bool;
    var phi_3894_: f32;
    var phi_3895_: bool;
    var phi_3912_: vec4<f32>;
    var phi_3925_: vec4<f32>;
    var phi_3938_: vec4<f32>;
    var phi_3954_: vec4<f32>;
    var phi_3967_: vec4<f32>;
    var phi_3980_: vec4<f32>;
    var phi_3993_: vec4<f32>;
    var phi_4006_: vec4<f32>;
    var phi_4019_: vec4<f32>;
    var phi_4035_: vec4<f32>;
    var phi_4048_: vec4<f32>;
    var phi_4061_: vec4<f32>;
    var phi_4074_: vec4<f32>;
    var phi_4086_: bool;
    var phi_4113_: vec4<f32>;
    var phi_4126_: vec4<f32>;
    var phi_4139_: vec4<f32>;
    var phi_4151_: vec4<f32>;
    var phi_4164_: vec4<f32>;
    var phi_4177_: vec4<f32>;
    var phi_4254_: vec4<f32>;
    var phi_4267_: vec4<f32>;
    var phi_4280_: vec4<f32>;
    var phi_4334_: f32;
    var phi_4356_: bool;
    var phi_4372_: bool;
    var phi_4388_: bool;
    var phi_4404_: bool;
    var phi_4440_: bool;
    var phi_4456_: bool;
    var phi_4472_: bool;
    var phi_4488_: bool;
    var phi_4524_: bool;
    var phi_4540_: bool;
    var phi_4556_: bool;
    var phi_4572_: bool;
    var phi_4590_: u32;
    var phi_4624_: bool;
    var phi_4640_: bool;
    var phi_4656_: bool;
    var phi_4672_: bool;
    var phi_4591_: u32;
    var phi_11388_: bool;
    var phi_4739_: vec4<f32>;
    var phi_4752_: vec4<f32>;
    var phi_4765_: vec4<f32>;
    var phi_4778_: vec4<f32>;
    var phi_4791_: vec4<f32>;
    var phi_4804_: vec4<f32>;
    var phi_4882_: vec4<f32>;
    var phi_4895_: vec4<f32>;
    var phi_4908_: vec4<f32>;
    var phi_4962_: f32;
    var phi_4985_: bool;
    var phi_5001_: bool;
    var phi_5017_: bool;
    var phi_5033_: bool;
    var phi_5069_: bool;
    var phi_5085_: bool;
    var phi_5101_: bool;
    var phi_5117_: bool;
    var phi_5153_: bool;
    var phi_5169_: bool;
    var phi_5185_: bool;
    var phi_5201_: bool;
    var phi_5219_: u32;
    var phi_5253_: bool;
    var phi_5269_: bool;
    var phi_5285_: bool;
    var phi_5301_: bool;
    var phi_5220_: u32;
    var phi_11481_: bool;
    var phi_11542_: bool;
    var phi_5354_: f32;
    var phi_5355_: array<vec4<f32>, 3>;
    var phi_5356_: array<vec4<f32>, 3>;
    var phi_11541_: bool;
    var phi_5357_: f32;
    var phi_5358_: array<vec4<f32>, 3>;
    var phi_5359_: array<vec4<f32>, 3>;
    var phi_5360_: array<vec4<f32>, 3>;
    var phi_5361_: array<vec4<f32>, 3>;
    var phi_5382_: bool;
    var phi_5398_: bool;
    var phi_5417_: u32;
    var phi_5418_: u32;
    var phi_11533_: bool;
    var phi_5478_: bool;
    var phi_5496_: bool;
    var phi_5515_: bool;
    var phi_5531_: bool;
    var phi_5550_: u32;
    var phi_5551_: u32;
    var phi_11543_: bool;
    var phi_5611_: bool;
    var phi_5629_: bool;
    var phi_5665_: bool;
    var phi_5681_: bool;
    var phi_5700_: u32;
    var phi_5701_: u32;
    var phi_11555_: bool;
    var phi_5761_: bool;
    var phi_5779_: bool;
    var phi_5798_: bool;
    var phi_5814_: bool;
    var phi_5833_: u32;
    var phi_5834_: u32;
    var phi_11569_: bool;
    var phi_5894_: bool;
    var phi_5912_: bool;
    var phi_5948_: bool;
    var phi_5964_: bool;
    var phi_5983_: u32;
    var phi_5984_: u32;
    var phi_11581_: bool;
    var phi_6044_: bool;
    var phi_6062_: bool;
    var phi_6081_: bool;
    var phi_6097_: bool;
    var phi_6116_: u32;
    var phi_6117_: u32;
    var phi_11595_: bool;
    var phi_6177_: bool;
    var phi_6195_: bool;
    var phi_6231_: bool;
    var phi_6247_: bool;
    var phi_6266_: u32;
    var phi_6267_: u32;
    var phi_11607_: bool;
    var phi_6327_: bool;
    var phi_6345_: bool;
    var phi_6364_: bool;
    var phi_6380_: bool;
    var phi_6399_: u32;
    var phi_6400_: u32;
    var phi_11621_: bool;
    var phi_6460_: bool;
    var phi_6478_: bool;
    var phi_6514_: bool;
    var phi_6530_: bool;
    var phi_6549_: u32;
    var phi_6550_: u32;
    var phi_11633_: bool;
    var phi_6610_: bool;
    var phi_6628_: bool;
    var phi_6647_: bool;
    var phi_6663_: bool;
    var phi_6682_: u32;
    var phi_6683_: u32;
    var phi_11647_: bool;
    var phi_6743_: bool;
    var phi_6761_: bool;
    var phi_6797_: bool;
    var phi_6813_: bool;
    var phi_6832_: u32;
    var phi_6833_: u32;
    var phi_11659_: bool;
    var phi_6893_: bool;
    var phi_6911_: bool;
    var phi_6930_: bool;
    var phi_6946_: bool;
    var phi_6965_: u32;
    var phi_6966_: u32;
    var phi_11673_: bool;
    var phi_7026_: bool;
    var phi_7044_: bool;
    var phi_7083_: bool;
    var phi_7099_: bool;
    var phi_7118_: u32;
    var phi_7119_: u32;
    var phi_11685_: bool;
    var phi_7179_: bool;
    var phi_7197_: bool;
    var phi_7216_: bool;
    var phi_7232_: bool;
    var phi_7251_: u32;
    var phi_7252_: u32;
    var phi_11699_: bool;
    var phi_7312_: bool;
    var phi_7330_: bool;
    var phi_7366_: bool;
    var phi_7382_: bool;
    var phi_7401_: u32;
    var phi_7402_: u32;
    var phi_11711_: bool;
    var phi_7462_: bool;
    var phi_7480_: bool;
    var phi_7499_: bool;
    var phi_7515_: bool;
    var phi_7534_: u32;
    var phi_7535_: u32;
    var phi_11725_: bool;
    var phi_7595_: bool;
    var phi_7613_: bool;
    var phi_7649_: bool;
    var phi_7665_: bool;
    var phi_7684_: u32;
    var phi_7685_: u32;
    var phi_11737_: bool;
    var phi_7745_: bool;
    var phi_7763_: bool;
    var phi_7782_: bool;
    var phi_7798_: bool;
    var phi_7817_: u32;
    var phi_7818_: u32;
    var phi_11751_: bool;
    var phi_7878_: bool;
    var phi_7896_: bool;
    var phi_7932_: bool;
    var phi_7948_: bool;
    var phi_7967_: u32;
    var phi_7968_: u32;
    var phi_11763_: bool;
    var phi_8028_: bool;
    var phi_8046_: bool;
    var phi_8065_: bool;
    var phi_8081_: bool;
    var phi_8100_: u32;
    var phi_8101_: u32;
    var phi_11777_: bool;
    var phi_8161_: bool;
    var phi_8179_: bool;
    var phi_8215_: bool;
    var phi_8231_: bool;
    var phi_8250_: u32;
    var phi_8251_: u32;
    var phi_11789_: bool;
    var phi_8311_: bool;
    var phi_8329_: bool;
    var phi_8348_: bool;
    var phi_8364_: bool;
    var phi_8383_: u32;
    var phi_8384_: u32;
    var phi_11803_: bool;
    var phi_8444_: bool;
    var phi_8462_: bool;
    var phi_8498_: bool;
    var phi_8514_: bool;
    var phi_8533_: u32;
    var phi_8534_: u32;
    var phi_11815_: bool;
    var phi_8594_: bool;
    var phi_8612_: bool;
    var phi_8631_: bool;
    var phi_8647_: bool;
    var phi_8666_: u32;
    var phi_8667_: u32;
    var phi_11829_: bool;
    var phi_8727_: bool;
    var phi_8745_: bool;
    var phi_11849_: bool;
    var phi_8777_: bool;
    var phi_8812_: u32;
    var phi_8813_: u32;
    var phi_11841_: bool;
    var phi_8873_: bool;
    var phi_8947_: u32;
    var phi_8950_: f32;
    var phi_8952_: f32;
    var phi_8975_: vec4<f32>;
    var phi_8987_: bool;
    var phi_9007_: vec4<f32>;
    var phi_9020_: vec4<f32>;
    var phi_9033_: vec4<f32>;
    var phi_9046_: vec4<f32>;
    var phi_9059_: vec4<f32>;
    var phi_9072_: vec4<f32>;
    var phi_9139_: vec4<f32>;
    var phi_9152_: vec4<f32>;
    var phi_9165_: vec4<f32>;
    var phi_9177_: vec4<f32>;
    var phi_9190_: vec4<f32>;
    var phi_9203_: vec4<f32>;
    var phi_9251_: f32;
    var phi_9264_: bool;
    var phi_9286_: vec4<f32>;
    var phi_9299_: vec4<f32>;
    var phi_9312_: vec4<f32>;
    var phi_9325_: vec4<f32>;
    var phi_9338_: vec4<f32>;
    var phi_9351_: vec4<f32>;
    var phi_9419_: vec4<f32>;
    var phi_9432_: vec4<f32>;
    var phi_9445_: vec4<f32>;
    var phi_9458_: vec4<f32>;
    var phi_9471_: vec4<f32>;
    var phi_9484_: vec4<f32>;
    var phi_9532_: f32;
    var phi_9545_: bool;
    var phi_9552_: f32;
    var phi_8948_: u32;
    var phi_8951_: f32;
    var phi_8953_: f32;
    var phi_11140_: bool;
    var local_56_: f32;
    var phi_9564_: bool;
    var local_57_: f32;
    var phi_9580_: bool;
    var phi_11203_: bool;
    var phi_9587_: type_20_;
    var phi_9631_: u32;
    var phi_9634_: f32;
    var phi_9636_: f32;
    var phi_9659_: vec4<f32>;
    var phi_9671_: bool;
    var phi_9691_: vec4<f32>;
    var phi_9704_: vec4<f32>;
    var phi_9717_: vec4<f32>;
    var phi_9730_: vec4<f32>;
    var phi_9743_: vec4<f32>;
    var phi_9756_: vec4<f32>;
    var phi_9823_: vec4<f32>;
    var phi_9836_: vec4<f32>;
    var phi_9849_: vec4<f32>;
    var phi_9861_: vec4<f32>;
    var phi_9874_: vec4<f32>;
    var phi_9887_: vec4<f32>;
    var phi_9935_: f32;
    var phi_9948_: bool;
    var phi_9970_: vec4<f32>;
    var phi_9983_: vec4<f32>;
    var phi_9996_: vec4<f32>;
    var phi_10009_: vec4<f32>;
    var phi_10022_: vec4<f32>;
    var phi_10035_: vec4<f32>;
    var phi_10103_: vec4<f32>;
    var phi_10116_: vec4<f32>;
    var phi_10129_: vec4<f32>;
    var phi_10142_: vec4<f32>;
    var phi_10155_: vec4<f32>;
    var phi_10168_: vec4<f32>;
    var phi_10216_: f32;
    var phi_10229_: bool;
    var phi_10236_: f32;
    var phi_9632_: u32;
    var phi_9635_: f32;
    var phi_9637_: f32;
    var phi_11179_: bool;
    var local_58_: f32;
    var phi_10248_: bool;
    var local_59_: f32;
    var phi_10264_: bool;
    var phi_11230_: bool;
    var phi_10271_: type_20_;
    var phi_11229_: bool;
    var phi_10276_: type_20_;
    var phi_11227_: bool;
    var phi_11226_: bool;
    var phi_10343_: u32;
    var phi_10346_: f32;
    var phi_10344_: u32;
    var phi_10347_: f32;
    var phi_11238_: bool;
    var local_60_: f32;
    var phi_10394_: bool;
    var phi_10434_: u32;
    var phi_10437_: f32;
    var phi_10435_: u32;
    var phi_10438_: f32;
    var phi_11235_: bool;
    var local_61_: f32;
    var phi_10485_: bool;
    var phi_10525_: u32;
    var phi_10528_: f32;
    var phi_10526_: u32;
    var phi_10529_: f32;
    var phi_11223_: bool;
    var local_62_: f32;
    var phi_10576_: bool;
    var phi_10599_: bool;
    var phi_11250_: bool;
    var phi_10605_: f32;
    var phi_11247_: bool;
    var phi_10606_: f32;
    var phi_11244_: bool;
    var phi_10607_: f32;
    var phi_10657_: u32;
    var phi_10660_: f32;
    var phi_10658_: u32;
    var phi_10661_: f32;
    var phi_11258_: bool;
    var local_63_: f32;
    var phi_10708_: bool;
    var phi_10748_: u32;
    var phi_10751_: f32;
    var phi_10749_: u32;
    var phi_10752_: f32;
    var phi_11255_: bool;
    var local_64_: f32;
    var phi_10799_: bool;
    var phi_10839_: u32;
    var phi_10842_: f32;
    var phi_10840_: u32;
    var phi_10843_: f32;
    var phi_11241_: bool;
    var local_65_: f32;
    var phi_10890_: bool;
    var phi_10913_: bool;
    var phi_10919_: f32;
    var phi_10920_: f32;
    var phi_10921_: f32;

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
                                            phi_11914_ = false;
                                            phi_258_ = 0u;
                                            loop {
                                                let _e191_ = phi_11914_;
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
                                                                        phi_11988_ = true;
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
                                                                            phi_11988_ = true;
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
                                                                    phi_11988_ = true;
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
                                                                        phi_11988_ = true;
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
                                                        phi_11988_ = true;
                                                        break;
                                                    }
                                                    buf_l[_e328_] = _e325_.member;
                                                    if _e168_ {
                                                    } else {
                                                        if _e329_ {
                                                        } else {
                                                            phi_11988_ = true;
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
                                                                                    phi_11988_ = true;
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
                                                                                        phi_11988_ = true;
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
                                                                                phi_11988_ = true;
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
                                                                                    phi_11988_ = true;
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
                                                                phi_11988_ = true;
                                                                break;
                                                            }
                                                            buf_l[_e140_] = _e466_.member;
                                                            if _e168_ {
                                                            } else {
                                                                if _e469_ {
                                                                } else {
                                                                    phi_11988_ = true;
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
                                                                        phi_11988_ = true;
                                                                        break;
                                                                    }
                                                                    let _e486_ = buf_l[_e483_];
                                                                    let _e489_ = local_29_[0];
                                                                    if (_e481_ < 320u) {
                                                                    } else {
                                                                        phi_11988_ = true;
                                                                        break;
                                                                    }
                                                                    let _e492_ = buf_l[_e481_];
                                                                    let _e493_ = (_e480_ + 34u);
                                                                    if (_e493_ < 320u) {
                                                                    } else {
                                                                        phi_11988_ = true;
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
                                                                                phi_11964_ = true;
                                                                                break;
                                                                            }
                                                                            let _e506_ = local_29_[_e501_];
                                                                            let _e507_ = (2u * _e501_);
                                                                            let _e508_ = (_e481_ - _e507_);
                                                                            if (_e508_ < 320u) {
                                                                            } else {
                                                                                phi_11964_ = true;
                                                                                break;
                                                                            }
                                                                            let _e511_ = buf_l[_e508_];
                                                                            let _e513_ = (_e481_ - (30u - _e507_));
                                                                            if (_e513_ < 320u) {
                                                                            } else {
                                                                                phi_11964_ = true;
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
                                                                        phi_11964_ = _e191_;
                                                                        if !(_e504_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e527_ = phi_11964_;
                                                                    phi_11988_ = _e527_;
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
                                                                    phi_11971_ = _e527_;
                                                                    phi_1068_ = bitcast<f32>(select(_e530_, 0u, _e535_));
                                                                } else {
                                                                    if (_e173_ == 2u) {
                                                                        local_30_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                        let _e539_ = (_e480_ + 33u);
                                                                        if (_e539_ < 320u) {
                                                                        } else {
                                                                            phi_11988_ = true;
                                                                            break;
                                                                        }
                                                                        let _e542_ = buf_l[_e539_];
                                                                        let _e545_ = local_30_[0];
                                                                        if (_e481_ < 320u) {
                                                                        } else {
                                                                            phi_11988_ = true;
                                                                            break;
                                                                        }
                                                                        let _e548_ = buf_l[_e481_];
                                                                        let _e549_ = (_e480_ + 2u);
                                                                        if (_e549_ < 320u) {
                                                                        } else {
                                                                            phi_11988_ = true;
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
                                                                                    phi_11961_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e562_ = local_30_[_e557_];
                                                                                let _e563_ = (2u * _e557_);
                                                                                let _e564_ = (_e481_ - _e563_);
                                                                                if (_e564_ < 320u) {
                                                                                } else {
                                                                                    phi_11961_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e567_ = buf_l[_e564_];
                                                                                let _e569_ = (_e481_ - (62u - _e563_));
                                                                                if (_e569_ < 320u) {
                                                                                } else {
                                                                                    phi_11961_ = true;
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
                                                                            phi_11961_ = _e191_;
                                                                            if !(_e560_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e583_ = phi_11961_;
                                                                        phi_11988_ = _e583_;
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
                                                                        phi_11974_ = _e583_;
                                                                        phi_1067_ = bitcast<f32>(select(_e586_, 0u, _e591_));
                                                                    } else {
                                                                        if _e174_ {
                                                                            local_31_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                            let _e594_ = (_e480_ + 53u);
                                                                            if (_e594_ < 320u) {
                                                                            } else {
                                                                                phi_11988_ = true;
                                                                                break;
                                                                            }
                                                                            let _e597_ = buf_l[_e594_];
                                                                            let _e600_ = local_31_[0];
                                                                            if (_e481_ < 320u) {
                                                                            } else {
                                                                                phi_11988_ = true;
                                                                                break;
                                                                            }
                                                                            let _e603_ = buf_l[_e481_];
                                                                            let _e604_ = (_e480_ + 42u);
                                                                            if (_e604_ < 320u) {
                                                                            } else {
                                                                                phi_11988_ = true;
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
                                                                                        phi_11904_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e617_ = local_31_[_e612_];
                                                                                    let _e618_ = (2u * _e612_);
                                                                                    let _e619_ = (_e481_ - _e618_);
                                                                                    if (_e619_ < 320u) {
                                                                                    } else {
                                                                                        phi_11904_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e622_ = buf_l[_e619_];
                                                                                    let _e624_ = (_e481_ - (22u - _e618_));
                                                                                    if (_e624_ < 320u) {
                                                                                    } else {
                                                                                        phi_11904_ = true;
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
                                                                                phi_11904_ = _e191_;
                                                                                if !(_e615_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e638_ = phi_11904_;
                                                                            phi_11988_ = _e638_;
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
                                                                            phi_11977_ = _e638_;
                                                                            phi_1066_ = bitcast<f32>(select(_e641_, 0u, _e646_));
                                                                        } else {
                                                                            if (_e481_ < 320u) {
                                                                            } else {
                                                                                phi_11988_ = true;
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
                                                                            phi_11977_ = _e191_;
                                                                            phi_1066_ = bitcast<f32>(select(_e652_, 0u, _e657_));
                                                                        }
                                                                        let _e661_ = phi_11977_;
                                                                        let _e663_ = phi_1066_;
                                                                        phi_11974_ = _e661_;
                                                                        phi_1067_ = _e663_;
                                                                    }
                                                                    let _e665_ = phi_11974_;
                                                                    let _e667_ = phi_1067_;
                                                                    phi_11971_ = _e665_;
                                                                    phi_1068_ = _e667_;
                                                                }
                                                                let _e669_ = phi_11971_;
                                                                let _e671_ = phi_1068_;
                                                                let _e674_ = ((_e186_ + (_e473_ * _e146_)) + _e477_);
                                                                let _e675_ = (_e674_ < _e134_);
                                                                if _e675_ {
                                                                    if _e675_ {
                                                                    } else {
                                                                        phi_11988_ = true;
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e674_] = _e671_;
                                                                }
                                                                if _e168_ {
                                                                    phi_11993_ = _e669_;
                                                                } else {
                                                                    if _e482_ {
                                                                        local_26_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                        let _e678_ = (_e480_ + 49u);
                                                                        if (_e678_ < 320u) {
                                                                        } else {
                                                                            phi_11988_ = true;
                                                                            break;
                                                                        }
                                                                        let _e681_ = buf_r[_e678_];
                                                                        let _e684_ = local_26_[0];
                                                                        if (_e481_ < 320u) {
                                                                        } else {
                                                                            phi_11988_ = true;
                                                                            break;
                                                                        }
                                                                        let _e687_ = buf_r[_e481_];
                                                                        let _e688_ = (_e480_ + 34u);
                                                                        if (_e688_ < 320u) {
                                                                        } else {
                                                                            phi_11988_ = true;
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
                                                                                    phi_11985_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e701_ = local_26_[_e696_];
                                                                                let _e702_ = (2u * _e696_);
                                                                                let _e703_ = (_e481_ - _e702_);
                                                                                if (_e703_ < 320u) {
                                                                                } else {
                                                                                    phi_11985_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e706_ = buf_r[_e703_];
                                                                                let _e708_ = (_e481_ - (30u - _e702_));
                                                                                if (_e708_ < 320u) {
                                                                                } else {
                                                                                    phi_11985_ = true;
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
                                                                            phi_11985_ = _e669_;
                                                                            if !(_e699_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e722_ = phi_11985_;
                                                                        phi_11988_ = _e722_;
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
                                                                        phi_11995_ = _e722_;
                                                                        phi_1383_ = bitcast<f32>(select(_e725_, 0u, _e730_));
                                                                    } else {
                                                                        if (_e173_ == 2u) {
                                                                            local_27_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                            let _e734_ = (_e480_ + 33u);
                                                                            if (_e734_ < 320u) {
                                                                            } else {
                                                                                phi_11988_ = true;
                                                                                break;
                                                                            }
                                                                            let _e737_ = buf_r[_e734_];
                                                                            let _e740_ = local_27_[0];
                                                                            if (_e481_ < 320u) {
                                                                            } else {
                                                                                phi_11988_ = true;
                                                                                break;
                                                                            }
                                                                            let _e743_ = buf_r[_e481_];
                                                                            let _e744_ = (_e480_ + 2u);
                                                                            if (_e744_ < 320u) {
                                                                            } else {
                                                                                phi_11988_ = true;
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
                                                                                        phi_11982_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e757_ = local_27_[_e752_];
                                                                                    let _e758_ = (2u * _e752_);
                                                                                    let _e759_ = (_e481_ - _e758_);
                                                                                    if (_e759_ < 320u) {
                                                                                    } else {
                                                                                        phi_11982_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e762_ = buf_r[_e759_];
                                                                                    let _e764_ = (_e481_ - (62u - _e758_));
                                                                                    if (_e764_ < 320u) {
                                                                                    } else {
                                                                                        phi_11982_ = true;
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
                                                                                phi_11982_ = _e669_;
                                                                                if !(_e755_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e778_ = phi_11982_;
                                                                            phi_11988_ = _e778_;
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
                                                                            phi_11998_ = _e778_;
                                                                            phi_1382_ = bitcast<f32>(select(_e781_, 0u, _e786_));
                                                                        } else {
                                                                            if _e174_ {
                                                                                local_28_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                                let _e789_ = (_e480_ + 53u);
                                                                                if (_e789_ < 320u) {
                                                                                } else {
                                                                                    phi_11988_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e792_ = buf_r[_e789_];
                                                                                let _e795_ = local_28_[0];
                                                                                if (_e481_ < 320u) {
                                                                                } else {
                                                                                    phi_11988_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e798_ = buf_r[_e481_];
                                                                                let _e799_ = (_e480_ + 42u);
                                                                                if (_e799_ < 320u) {
                                                                                } else {
                                                                                    phi_11988_ = true;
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
                                                                                            phi_11967_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e812_ = local_28_[_e807_];
                                                                                        let _e813_ = (2u * _e807_);
                                                                                        let _e814_ = (_e481_ - _e813_);
                                                                                        if (_e814_ < 320u) {
                                                                                        } else {
                                                                                            phi_11967_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e817_ = buf_r[_e814_];
                                                                                        let _e819_ = (_e481_ - (22u - _e813_));
                                                                                        if (_e819_ < 320u) {
                                                                                        } else {
                                                                                            phi_11967_ = true;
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
                                                                                    phi_11967_ = _e669_;
                                                                                    if !(_e810_) {
                                                                                        break;
                                                                                    }
                                                                                }
                                                                                let _e833_ = phi_11967_;
                                                                                phi_11988_ = _e833_;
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
                                                                                phi_12001_ = _e833_;
                                                                                phi_1381_ = bitcast<f32>(select(_e836_, 0u, _e841_));
                                                                            } else {
                                                                                if (_e481_ < 320u) {
                                                                                } else {
                                                                                    phi_11988_ = true;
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
                                                                                phi_12001_ = _e669_;
                                                                                phi_1381_ = bitcast<f32>(select(_e847_, 0u, _e852_));
                                                                            }
                                                                            let _e856_ = phi_12001_;
                                                                            let _e858_ = phi_1381_;
                                                                            phi_11998_ = _e856_;
                                                                            phi_1382_ = _e858_;
                                                                        }
                                                                        let _e860_ = phi_11998_;
                                                                        let _e862_ = phi_1382_;
                                                                        phi_11995_ = _e860_;
                                                                        phi_1383_ = _e862_;
                                                                    }
                                                                    let _e864_ = phi_11995_;
                                                                    let _e866_ = phi_1383_;
                                                                    let _e870_ = ((_e186_ + ((_e163_ + _e473_) * _e146_)) + _e477_);
                                                                    let _e871_ = (_e870_ < _e134_);
                                                                    if _e871_ {
                                                                        if _e871_ {
                                                                        } else {
                                                                            phi_11988_ = true;
                                                                            break;
                                                                        }
                                                                        primary_out.member[_e870_] = _e866_;
                                                                    }
                                                                    phi_11993_ = _e864_;
                                                                }
                                                                let _e875_ = phi_11993_;
                                                                phi_11992_ = _e875_;
                                                            } else {
                                                                phi_11992_ = _e191_;
                                                            }
                                                            let _e877_ = phi_11992_;
                                                            phi_11991_ = _e877_;
                                                        } else {
                                                            phi_11991_ = _e191_;
                                                        }
                                                        let _e879_ = phi_11991_;
                                                        phi_11990_ = _e879_;
                                                    } else {
                                                        if (_e195_ < _e146_) {
                                                            let _e883_ = ((_e186_ + (_e473_ * _e146_)) + _e195_);
                                                            if _e329_ {
                                                            } else {
                                                                phi_11988_ = true;
                                                                break;
                                                            }
                                                            let _e884_ = buf_l[_e328_];
                                                            let _e885_ = (_e883_ < _e134_);
                                                            if _e885_ {
                                                                if _e885_ {
                                                                } else {
                                                                    phi_11988_ = true;
                                                                    break;
                                                                }
                                                                primary_out.member[_e883_] = _e884_;
                                                            }
                                                            if _e168_ {
                                                            } else {
                                                                let _e891_ = ((_e186_ + ((_e163_ + _e473_) * _e146_)) + _e195_);
                                                                if _e329_ {
                                                                } else {
                                                                    phi_11988_ = true;
                                                                    break;
                                                                }
                                                                let _e893_ = buf_r[_e328_];
                                                                let _e894_ = (_e891_ < _e134_);
                                                                if _e894_ {
                                                                    if _e894_ {
                                                                    } else {
                                                                        phi_11988_ = true;
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e891_] = _e893_;
                                                                }
                                                            }
                                                        }
                                                        phi_11990_ = _e191_;
                                                    }
                                                    let _e898_ = phi_11990_;
                                                    workgroupBarrier();
                                                    phi_11989_ = _e898_;
                                                    phi_259_ = (_e193_ + 1u);
                                                } else {
                                                    phi_11989_ = _e191_;
                                                    phi_259_ = u32();
                                                }
                                                let _e901_ = phi_11989_;
                                                let _e903_ = phi_259_;
                                                phi_11914_ = _e901_;
                                                phi_258_ = _e903_;
                                                phi_11988_ = _e901_;
                                                if !(_e194_) {
                                                    break;
                                                }
                                            }
                                            let _e906_ = phi_11988_;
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
                                                                                phi_11881_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1016_ = local_23_[_e1011_];
                                                                            let _e1017_ = (2u * _e1011_);
                                                                            let _e1018_ = (_e991_ - _e1017_);
                                                                            if (_e1018_ < 320u) {
                                                                            } else {
                                                                                phi_11881_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1021_ = buf_l[_e1018_];
                                                                            let _e1023_ = (_e991_ - (30u - _e1017_));
                                                                            if (_e1023_ < 320u) {
                                                                            } else {
                                                                                phi_11881_ = true;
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
                                                                        phi_11881_ = false;
                                                                        if !(_e1014_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e1037_ = phi_11881_;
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
                                                                    phi_11887_ = _e1037_;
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
                                                                                    phi_11878_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1072_ = local_24_[_e1067_];
                                                                                let _e1073_ = (2u * _e1067_);
                                                                                let _e1074_ = (_e991_ - _e1073_);
                                                                                if (_e1074_ < 320u) {
                                                                                } else {
                                                                                    phi_11878_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1077_ = buf_l[_e1074_];
                                                                                let _e1079_ = (_e991_ - (62u - _e1073_));
                                                                                if (_e1079_ < 320u) {
                                                                                } else {
                                                                                    phi_11878_ = true;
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
                                                                            phi_11878_ = false;
                                                                            if !(_e1070_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e1093_ = phi_11878_;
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
                                                                        phi_11890_ = _e1093_;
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
                                                                                        phi_11856_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1127_ = local_25_[_e1122_];
                                                                                    let _e1128_ = (2u * _e1122_);
                                                                                    let _e1129_ = (_e991_ - _e1128_);
                                                                                    if (_e1129_ < 320u) {
                                                                                    } else {
                                                                                        phi_11856_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1132_ = buf_l[_e1129_];
                                                                                    let _e1134_ = (_e991_ - (22u - _e1128_));
                                                                                    if (_e1134_ < 320u) {
                                                                                    } else {
                                                                                        phi_11856_ = true;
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
                                                                                phi_11856_ = false;
                                                                                if !(_e1125_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e1148_ = phi_11856_;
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
                                                                            phi_11893_ = _e1148_;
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
                                                                            phi_11893_ = false;
                                                                            phi_1925_ = bitcast<f32>(select(_e1162_, 0u, _e1167_));
                                                                        }
                                                                        let _e1171_ = phi_11893_;
                                                                        let _e1173_ = phi_1925_;
                                                                        phi_11890_ = _e1171_;
                                                                        phi_1926_ = _e1173_;
                                                                    }
                                                                    let _e1175_ = phi_11890_;
                                                                    let _e1177_ = phi_1926_;
                                                                    phi_11887_ = _e1175_;
                                                                    phi_1927_ = _e1177_;
                                                                }
                                                                let _e1179_ = phi_11887_;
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
                                                                                    phi_11901_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1205_ = local_20_[_e1200_];
                                                                                let _e1206_ = (2u * _e1200_);
                                                                                let _e1207_ = (_e991_ - _e1206_);
                                                                                if (_e1207_ < 320u) {
                                                                                } else {
                                                                                    phi_11901_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1210_ = buf_r[_e1207_];
                                                                                let _e1212_ = (_e991_ - (30u - _e1206_));
                                                                                if (_e1212_ < 320u) {
                                                                                } else {
                                                                                    phi_11901_ = true;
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
                                                                            phi_11901_ = _e1179_;
                                                                            if !(_e1203_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e1226_ = phi_11901_;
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
                                                                                        phi_11898_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1261_ = local_21_[_e1256_];
                                                                                    let _e1262_ = (2u * _e1256_);
                                                                                    let _e1263_ = (_e991_ - _e1262_);
                                                                                    if (_e1263_ < 320u) {
                                                                                    } else {
                                                                                        phi_11898_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1266_ = buf_r[_e1263_];
                                                                                    let _e1268_ = (_e991_ - (62u - _e1262_));
                                                                                    if (_e1268_ < 320u) {
                                                                                    } else {
                                                                                        phi_11898_ = true;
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
                                                                                phi_11898_ = _e1179_;
                                                                                if !(_e1259_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e1282_ = phi_11898_;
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
                                                                                            phi_11884_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e1316_ = local_22_[_e1311_];
                                                                                        let _e1317_ = (2u * _e1311_);
                                                                                        let _e1318_ = (_e991_ - _e1317_);
                                                                                        if (_e1318_ < 320u) {
                                                                                        } else {
                                                                                            phi_11884_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e1321_ = buf_r[_e1318_];
                                                                                        let _e1323_ = (_e991_ - (22u - _e1317_));
                                                                                        if (_e1323_ < 320u) {
                                                                                        } else {
                                                                                            phi_11884_ = true;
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
                                                                                    phi_11884_ = _e1179_;
                                                                                    if !(_e1314_) {
                                                                                        break;
                                                                                    }
                                                                                }
                                                                                let _e1337_ = phi_11884_;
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
                                                if (_e140_ < 64u) {
                                                    let _e1487_ = ((_e1449_ + 256u) + _e140_);
                                                    if (_e1487_ < _e146_) {
                                                        let _e1490_ = ((_e123_.z * _e146_) + _e1487_);
                                                        let _e1491_ = (_e1490_ < _e132_);
                                                        if _e1491_ {
                                                            if _e1491_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e1494_ = dry_or_upstream_adj.member[_e1490_];
                                                            phi_2516_ = _e1494_;
                                                        } else {
                                                            phi_2516_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e1496_ = phi_2516_;
                                                        phi_2517_ = _e1496_;
                                                    } else {
                                                        phi_2517_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e1498_ = phi_2517_;
                                                    let _e1500_ = bitcast<u32>(_e1498_.x);
                                                    let _e1501_ = (_e1500_ & 2139095040u);
                                                    if (_e1501_ == 2139095040u) {
                                                        phi_2529_ = true;
                                                    } else {
                                                        phi_2529_ = (_e1501_ == 0u);
                                                    }
                                                    let _e1505_ = phi_2529_;
                                                    let _e1508_ = (256u + _e140_);
                                                    let _e1509_ = (_e1508_ < 320u);
                                                    if _e1509_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e1508_] = bitcast<f32>(select(_e1500_, 0u, _e1505_));
                                                    if _e1429_ {
                                                        phi_2562_ = 0f;
                                                    } else {
                                                        let _e1512_ = bitcast<u32>(_e1498_.y);
                                                        let _e1513_ = (_e1512_ & 2139095040u);
                                                        if (_e1513_ == 2139095040u) {
                                                            phi_2556_ = true;
                                                        } else {
                                                            phi_2556_ = (_e1513_ == 0u);
                                                        }
                                                        let _e1517_ = phi_2556_;
                                                        phi_2562_ = bitcast<f32>(select(_e1512_, 0u, _e1517_));
                                                    }
                                                    let _e1521_ = phi_2562_;
                                                    if _e1509_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e1508_] = _e1521_;
                                                }
                                                workgroupBarrier();
                                                let _e1523_ = (_e1439_ + _e140_);
                                                let _e1524_ = (_e1523_ < _e143_);
                                                if _e1524_ {
                                                    if (_e1432_ == 0u) {
                                                        let _e1526_ = (_e1523_ - _e1449_);
                                                        let _e1527_ = (_e1526_ < 320u);
                                                        if _e1527_ {
                                                            if _e1527_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e1529_ = buf_l[_e1526_];
                                                            let _e1530_ = bitcast<u32>(_e1529_);
                                                            let _e1531_ = (_e1530_ & 2139095040u);
                                                            if (_e1531_ == 2139095040u) {
                                                                phi_2601_ = true;
                                                            } else {
                                                                phi_2601_ = (_e1531_ == 0u);
                                                            }
                                                            let _e1535_ = phi_2601_;
                                                            phi_2607_ = bitcast<f32>(select(_e1530_, 0u, _e1535_));
                                                        } else {
                                                            phi_2607_ = 0f;
                                                        }
                                                        let _e1539_ = phi_2607_;
                                                        phi_11292_ = false;
                                                        phi_2892_ = _e1539_;
                                                    } else {
                                                        let _e1541_ = ((_e1523_ & 1u) != 0u);
                                                        if (_e1432_ == 1u) {
                                                            if _e1541_ {
                                                                let _e1546_ = (((_e1523_ + 15u) >> bitcast<u32>(1i)) - _e1449_);
                                                                if (_e1546_ < 320u) {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e1549_ = buf_l[_e1546_];
                                                                let _e1551_ = bitcast<u32>((0.5f * _e1549_));
                                                                let _e1552_ = (_e1551_ & 2139095040u);
                                                                if (_e1552_ == 2139095040u) {
                                                                    phi_2638_ = true;
                                                                } else {
                                                                    phi_2638_ = (_e1552_ == 0u);
                                                                }
                                                                let _e1556_ = phi_2638_;
                                                                phi_11297_ = false;
                                                                phi_2702_ = bitcast<f32>(select(_e1551_, 0u, _e1556_));
                                                            } else {
                                                                local_15_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                let _e1561_ = ((_e1523_ >> bitcast<u32>(1i)) - _e1449_);
                                                                phi_2647_ = 0u;
                                                                phi_2650_ = 0f;
                                                                loop {
                                                                    let _e1563_ = phi_2647_;
                                                                    let _e1565_ = phi_2650_;
                                                                    local_44_ = _e1565_;
                                                                    let _e1566_ = (_e1563_ < 8u);
                                                                    if _e1566_ {
                                                                        if _e1566_ {
                                                                        } else {
                                                                            phi_11285_ = true;
                                                                            break;
                                                                        }
                                                                        let _e1568_ = local_15_[_e1563_];
                                                                        let _e1569_ = (_e1561_ + _e1563_);
                                                                        if (_e1569_ < 320u) {
                                                                        } else {
                                                                            phi_11285_ = true;
                                                                            break;
                                                                        }
                                                                        let _e1572_ = buf_l[_e1569_];
                                                                        let _e1574_ = ((_e1561_ + 15u) - _e1563_);
                                                                        if (_e1574_ < 320u) {
                                                                        } else {
                                                                            phi_11285_ = true;
                                                                            break;
                                                                        }
                                                                        let _e1577_ = buf_l[_e1574_];
                                                                        phi_2648_ = (_e1563_ + 1u);
                                                                        phi_2651_ = (_e1565_ + (_e1568_ * (_e1572_ + _e1577_)));
                                                                    } else {
                                                                        phi_2648_ = u32();
                                                                        phi_2651_ = f32();
                                                                    }
                                                                    let _e1583_ = phi_2648_;
                                                                    let _e1585_ = phi_2651_;
                                                                    phi_2647_ = _e1583_;
                                                                    phi_2650_ = _e1585_;
                                                                    phi_11285_ = false;
                                                                    if !(_e1566_) {
                                                                        break;
                                                                    }
                                                                }
                                                                let _e1588_ = phi_11285_;
                                                                if _e1588_ {
                                                                    break;
                                                                }
                                                                let _e1590_ = local_44_;
                                                                let _e1591_ = bitcast<u32>(_e1590_);
                                                                let _e1592_ = (_e1591_ & 2139095040u);
                                                                if (_e1592_ == 2139095040u) {
                                                                    phi_2696_ = true;
                                                                } else {
                                                                    phi_2696_ = (_e1592_ == 0u);
                                                                }
                                                                let _e1596_ = phi_2696_;
                                                                phi_11297_ = _e1588_;
                                                                phi_2702_ = bitcast<f32>(select(_e1591_, 0u, _e1596_));
                                                            }
                                                            let _e1600_ = phi_11297_;
                                                            let _e1602_ = phi_2702_;
                                                            phi_11296_ = _e1600_;
                                                            phi_2891_ = _e1602_;
                                                        } else {
                                                            if (_e1432_ == 2u) {
                                                                if _e1541_ {
                                                                    let _e1607_ = (((_e1523_ + 31u) >> bitcast<u32>(1i)) - _e1449_);
                                                                    if (_e1607_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e1610_ = buf_l[_e1607_];
                                                                    let _e1612_ = bitcast<u32>((0.5f * _e1610_));
                                                                    let _e1613_ = (_e1612_ & 2139095040u);
                                                                    if (_e1613_ == 2139095040u) {
                                                                        phi_2731_ = true;
                                                                    } else {
                                                                        phi_2731_ = (_e1613_ == 0u);
                                                                    }
                                                                    let _e1617_ = phi_2731_;
                                                                    phi_11303_ = false;
                                                                    phi_2795_ = bitcast<f32>(select(_e1612_, 0u, _e1617_));
                                                                } else {
                                                                    local_16_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                    let _e1622_ = ((_e1523_ >> bitcast<u32>(1i)) - _e1449_);
                                                                    phi_2740_ = 0u;
                                                                    phi_2743_ = 0f;
                                                                    loop {
                                                                        let _e1624_ = phi_2740_;
                                                                        let _e1626_ = phi_2743_;
                                                                        local_45_ = _e1626_;
                                                                        let _e1627_ = (_e1624_ < 16u);
                                                                        if _e1627_ {
                                                                            if _e1627_ {
                                                                            } else {
                                                                                phi_11282_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1629_ = local_16_[_e1624_];
                                                                            let _e1630_ = (_e1622_ + _e1624_);
                                                                            if (_e1630_ < 320u) {
                                                                            } else {
                                                                                phi_11282_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1633_ = buf_l[_e1630_];
                                                                            let _e1635_ = ((_e1622_ + 31u) - _e1624_);
                                                                            if (_e1635_ < 320u) {
                                                                            } else {
                                                                                phi_11282_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1638_ = buf_l[_e1635_];
                                                                            phi_2741_ = (_e1624_ + 1u);
                                                                            phi_2744_ = (_e1626_ + (_e1629_ * (_e1633_ + _e1638_)));
                                                                        } else {
                                                                            phi_2741_ = u32();
                                                                            phi_2744_ = f32();
                                                                        }
                                                                        let _e1644_ = phi_2741_;
                                                                        let _e1646_ = phi_2744_;
                                                                        phi_2740_ = _e1644_;
                                                                        phi_2743_ = _e1646_;
                                                                        phi_11282_ = false;
                                                                        if !(_e1627_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e1649_ = phi_11282_;
                                                                    if _e1649_ {
                                                                        break;
                                                                    }
                                                                    let _e1651_ = local_45_;
                                                                    let _e1652_ = bitcast<u32>(_e1651_);
                                                                    let _e1653_ = (_e1652_ & 2139095040u);
                                                                    if (_e1653_ == 2139095040u) {
                                                                        phi_2789_ = true;
                                                                    } else {
                                                                        phi_2789_ = (_e1653_ == 0u);
                                                                    }
                                                                    let _e1657_ = phi_2789_;
                                                                    phi_11303_ = _e1649_;
                                                                    phi_2795_ = bitcast<f32>(select(_e1652_, 0u, _e1657_));
                                                                }
                                                                let _e1661_ = phi_11303_;
                                                                let _e1663_ = phi_2795_;
                                                                phi_11302_ = _e1661_;
                                                                phi_2890_ = _e1663_;
                                                            } else {
                                                                if _e1433_ {
                                                                    if _e1541_ {
                                                                        let _e1667_ = (((_e1523_ + 11u) >> bitcast<u32>(1i)) - _e1449_);
                                                                        if (_e1667_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1670_ = buf_l[_e1667_];
                                                                        let _e1672_ = bitcast<u32>((0.5f * _e1670_));
                                                                        let _e1673_ = (_e1672_ & 2139095040u);
                                                                        if (_e1673_ == 2139095040u) {
                                                                            phi_2824_ = true;
                                                                        } else {
                                                                            phi_2824_ = (_e1673_ == 0u);
                                                                        }
                                                                        let _e1677_ = phi_2824_;
                                                                        phi_11309_ = false;
                                                                        phi_2888_ = bitcast<f32>(select(_e1672_, 0u, _e1677_));
                                                                    } else {
                                                                        local_17_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                        let _e1682_ = ((_e1523_ >> bitcast<u32>(1i)) - _e1449_);
                                                                        phi_2833_ = 0u;
                                                                        phi_2836_ = 0f;
                                                                        loop {
                                                                            let _e1684_ = phi_2833_;
                                                                            let _e1686_ = phi_2836_;
                                                                            local_46_ = _e1686_;
                                                                            let _e1687_ = (_e1684_ < 6u);
                                                                            if _e1687_ {
                                                                                if _e1687_ {
                                                                                } else {
                                                                                    phi_11261_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1689_ = local_17_[_e1684_];
                                                                                let _e1690_ = (_e1682_ + _e1684_);
                                                                                if (_e1690_ < 320u) {
                                                                                } else {
                                                                                    phi_11261_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1693_ = buf_l[_e1690_];
                                                                                let _e1695_ = ((_e1682_ + 11u) - _e1684_);
                                                                                if (_e1695_ < 320u) {
                                                                                } else {
                                                                                    phi_11261_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1698_ = buf_l[_e1695_];
                                                                                phi_2834_ = (_e1684_ + 1u);
                                                                                phi_2837_ = (_e1686_ + (_e1689_ * (_e1693_ + _e1698_)));
                                                                            } else {
                                                                                phi_2834_ = u32();
                                                                                phi_2837_ = f32();
                                                                            }
                                                                            let _e1704_ = phi_2834_;
                                                                            let _e1706_ = phi_2837_;
                                                                            phi_2833_ = _e1704_;
                                                                            phi_2836_ = _e1706_;
                                                                            phi_11261_ = false;
                                                                            if !(_e1687_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e1709_ = phi_11261_;
                                                                        if _e1709_ {
                                                                            break;
                                                                        }
                                                                        let _e1711_ = local_46_;
                                                                        let _e1712_ = bitcast<u32>(_e1711_);
                                                                        let _e1713_ = (_e1712_ & 2139095040u);
                                                                        if (_e1713_ == 2139095040u) {
                                                                            phi_2882_ = true;
                                                                        } else {
                                                                            phi_2882_ = (_e1713_ == 0u);
                                                                        }
                                                                        let _e1717_ = phi_2882_;
                                                                        phi_11309_ = _e1709_;
                                                                        phi_2888_ = bitcast<f32>(select(_e1712_, 0u, _e1717_));
                                                                    }
                                                                    let _e1721_ = phi_11309_;
                                                                    let _e1723_ = phi_2888_;
                                                                    phi_11308_ = _e1721_;
                                                                    phi_2889_ = _e1723_;
                                                                } else {
                                                                    phi_11308_ = false;
                                                                    phi_2889_ = 0f;
                                                                }
                                                                let _e1725_ = phi_11308_;
                                                                let _e1727_ = phi_2889_;
                                                                phi_11302_ = _e1725_;
                                                                phi_2890_ = _e1727_;
                                                            }
                                                            let _e1729_ = phi_11302_;
                                                            let _e1731_ = phi_2890_;
                                                            phi_11296_ = _e1729_;
                                                            phi_2891_ = _e1731_;
                                                        }
                                                        let _e1733_ = phi_11296_;
                                                        let _e1735_ = phi_2891_;
                                                        phi_11292_ = _e1733_;
                                                        phi_2892_ = _e1735_;
                                                    }
                                                    let _e1737_ = phi_11292_;
                                                    let _e1739_ = phi_2892_;
                                                    phi_11291_ = _e1737_;
                                                    phi_2893_ = _e1739_;
                                                } else {
                                                    phi_11291_ = false;
                                                    phi_2893_ = 0f;
                                                }
                                                let _e1741_ = phi_11291_;
                                                let _e1743_ = phi_2893_;
                                                if _e1524_ {
                                                    if _e1429_ {
                                                        phi_11325_ = _e1741_;
                                                        phi_3218_ = f32();
                                                    } else {
                                                        if (_e1432_ == 0u) {
                                                            let _e1745_ = (_e1523_ - _e1449_);
                                                            let _e1746_ = (_e1745_ < 320u);
                                                            if _e1746_ {
                                                                if _e1746_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e1748_ = buf_r[_e1745_];
                                                                let _e1749_ = bitcast<u32>(_e1748_);
                                                                let _e1750_ = (_e1749_ & 2139095040u);
                                                                if (_e1750_ == 2139095040u) {
                                                                    phi_2926_ = true;
                                                                } else {
                                                                    phi_2926_ = (_e1750_ == 0u);
                                                                }
                                                                let _e1754_ = phi_2926_;
                                                                phi_2932_ = bitcast<f32>(select(_e1749_, 0u, _e1754_));
                                                            } else {
                                                                phi_2932_ = 0f;
                                                            }
                                                            let _e1758_ = phi_2932_;
                                                            phi_11326_ = _e1741_;
                                                            phi_3217_ = _e1758_;
                                                        } else {
                                                            let _e1760_ = ((_e1523_ & 1u) != 0u);
                                                            if (_e1432_ == 1u) {
                                                                if _e1760_ {
                                                                    let _e1765_ = (((_e1523_ + 15u) >> bitcast<u32>(1i)) - _e1449_);
                                                                    if (_e1765_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e1768_ = buf_r[_e1765_];
                                                                    let _e1770_ = bitcast<u32>((0.5f * _e1768_));
                                                                    let _e1771_ = (_e1770_ & 2139095040u);
                                                                    if (_e1771_ == 2139095040u) {
                                                                        phi_2963_ = true;
                                                                    } else {
                                                                        phi_2963_ = (_e1771_ == 0u);
                                                                    }
                                                                    let _e1775_ = phi_2963_;
                                                                    phi_11331_ = _e1741_;
                                                                    phi_3027_ = bitcast<f32>(select(_e1770_, 0u, _e1775_));
                                                                } else {
                                                                    local_12_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                    let _e1780_ = ((_e1523_ >> bitcast<u32>(1i)) - _e1449_);
                                                                    phi_2972_ = 0u;
                                                                    phi_2975_ = 0f;
                                                                    loop {
                                                                        let _e1782_ = phi_2972_;
                                                                        let _e1784_ = phi_2975_;
                                                                        local_47_ = _e1784_;
                                                                        let _e1785_ = (_e1782_ < 8u);
                                                                        if _e1785_ {
                                                                            if _e1785_ {
                                                                            } else {
                                                                                phi_11317_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1787_ = local_12_[_e1782_];
                                                                            let _e1788_ = (_e1780_ + _e1782_);
                                                                            if (_e1788_ < 320u) {
                                                                            } else {
                                                                                phi_11317_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1791_ = buf_r[_e1788_];
                                                                            let _e1793_ = ((_e1780_ + 15u) - _e1782_);
                                                                            if (_e1793_ < 320u) {
                                                                            } else {
                                                                                phi_11317_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1796_ = buf_r[_e1793_];
                                                                            phi_2973_ = (_e1782_ + 1u);
                                                                            phi_2976_ = (_e1784_ + (_e1787_ * (_e1791_ + _e1796_)));
                                                                        } else {
                                                                            phi_2973_ = u32();
                                                                            phi_2976_ = f32();
                                                                        }
                                                                        let _e1802_ = phi_2973_;
                                                                        let _e1804_ = phi_2976_;
                                                                        phi_2972_ = _e1802_;
                                                                        phi_2975_ = _e1804_;
                                                                        phi_11317_ = _e1741_;
                                                                        if !(_e1785_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e1807_ = phi_11317_;
                                                                    if _e1807_ {
                                                                        break;
                                                                    }
                                                                    let _e1809_ = local_47_;
                                                                    let _e1810_ = bitcast<u32>(_e1809_);
                                                                    let _e1811_ = (_e1810_ & 2139095040u);
                                                                    if (_e1811_ == 2139095040u) {
                                                                        phi_3021_ = true;
                                                                    } else {
                                                                        phi_3021_ = (_e1811_ == 0u);
                                                                    }
                                                                    let _e1815_ = phi_3021_;
                                                                    phi_11331_ = _e1807_;
                                                                    phi_3027_ = bitcast<f32>(select(_e1810_, 0u, _e1815_));
                                                                }
                                                                let _e1819_ = phi_11331_;
                                                                let _e1821_ = phi_3027_;
                                                                phi_11330_ = _e1819_;
                                                                phi_3216_ = _e1821_;
                                                            } else {
                                                                if (_e1432_ == 2u) {
                                                                    if _e1760_ {
                                                                        let _e1826_ = (((_e1523_ + 31u) >> bitcast<u32>(1i)) - _e1449_);
                                                                        if (_e1826_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e1829_ = buf_r[_e1826_];
                                                                        let _e1831_ = bitcast<u32>((0.5f * _e1829_));
                                                                        let _e1832_ = (_e1831_ & 2139095040u);
                                                                        if (_e1832_ == 2139095040u) {
                                                                            phi_3056_ = true;
                                                                        } else {
                                                                            phi_3056_ = (_e1832_ == 0u);
                                                                        }
                                                                        let _e1836_ = phi_3056_;
                                                                        phi_11337_ = _e1741_;
                                                                        phi_3120_ = bitcast<f32>(select(_e1831_, 0u, _e1836_));
                                                                    } else {
                                                                        local_13_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                        let _e1841_ = ((_e1523_ >> bitcast<u32>(1i)) - _e1449_);
                                                                        phi_3065_ = 0u;
                                                                        phi_3068_ = 0f;
                                                                        loop {
                                                                            let _e1843_ = phi_3065_;
                                                                            let _e1845_ = phi_3068_;
                                                                            local_48_ = _e1845_;
                                                                            let _e1846_ = (_e1843_ < 16u);
                                                                            if _e1846_ {
                                                                                if _e1846_ {
                                                                                } else {
                                                                                    phi_11314_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1848_ = local_13_[_e1843_];
                                                                                let _e1849_ = (_e1841_ + _e1843_);
                                                                                if (_e1849_ < 320u) {
                                                                                } else {
                                                                                    phi_11314_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1852_ = buf_r[_e1849_];
                                                                                let _e1854_ = ((_e1841_ + 31u) - _e1843_);
                                                                                if (_e1854_ < 320u) {
                                                                                } else {
                                                                                    phi_11314_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e1857_ = buf_r[_e1854_];
                                                                                phi_3066_ = (_e1843_ + 1u);
                                                                                phi_3069_ = (_e1845_ + (_e1848_ * (_e1852_ + _e1857_)));
                                                                            } else {
                                                                                phi_3066_ = u32();
                                                                                phi_3069_ = f32();
                                                                            }
                                                                            let _e1863_ = phi_3066_;
                                                                            let _e1865_ = phi_3069_;
                                                                            phi_3065_ = _e1863_;
                                                                            phi_3068_ = _e1865_;
                                                                            phi_11314_ = _e1741_;
                                                                            if !(_e1846_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e1868_ = phi_11314_;
                                                                        if _e1868_ {
                                                                            break;
                                                                        }
                                                                        let _e1870_ = local_48_;
                                                                        let _e1871_ = bitcast<u32>(_e1870_);
                                                                        let _e1872_ = (_e1871_ & 2139095040u);
                                                                        if (_e1872_ == 2139095040u) {
                                                                            phi_3114_ = true;
                                                                        } else {
                                                                            phi_3114_ = (_e1872_ == 0u);
                                                                        }
                                                                        let _e1876_ = phi_3114_;
                                                                        phi_11337_ = _e1868_;
                                                                        phi_3120_ = bitcast<f32>(select(_e1871_, 0u, _e1876_));
                                                                    }
                                                                    let _e1880_ = phi_11337_;
                                                                    let _e1882_ = phi_3120_;
                                                                    phi_11336_ = _e1880_;
                                                                    phi_3215_ = _e1882_;
                                                                } else {
                                                                    if _e1433_ {
                                                                        if _e1760_ {
                                                                            let _e1886_ = (((_e1523_ + 11u) >> bitcast<u32>(1i)) - _e1449_);
                                                                            if (_e1886_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e1889_ = buf_r[_e1886_];
                                                                            let _e1891_ = bitcast<u32>((0.5f * _e1889_));
                                                                            let _e1892_ = (_e1891_ & 2139095040u);
                                                                            if (_e1892_ == 2139095040u) {
                                                                                phi_3149_ = true;
                                                                            } else {
                                                                                phi_3149_ = (_e1892_ == 0u);
                                                                            }
                                                                            let _e1896_ = phi_3149_;
                                                                            phi_11343_ = _e1741_;
                                                                            phi_3213_ = bitcast<f32>(select(_e1891_, 0u, _e1896_));
                                                                        } else {
                                                                            local_14_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                            let _e1901_ = ((_e1523_ >> bitcast<u32>(1i)) - _e1449_);
                                                                            phi_3158_ = 0u;
                                                                            phi_3161_ = 0f;
                                                                            loop {
                                                                                let _e1903_ = phi_3158_;
                                                                                let _e1905_ = phi_3161_;
                                                                                local_49_ = _e1905_;
                                                                                let _e1906_ = (_e1903_ < 6u);
                                                                                if _e1906_ {
                                                                                    if _e1906_ {
                                                                                    } else {
                                                                                        phi_11288_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1908_ = local_14_[_e1903_];
                                                                                    let _e1909_ = (_e1901_ + _e1903_);
                                                                                    if (_e1909_ < 320u) {
                                                                                    } else {
                                                                                        phi_11288_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1912_ = buf_r[_e1909_];
                                                                                    let _e1914_ = ((_e1901_ + 11u) - _e1903_);
                                                                                    if (_e1914_ < 320u) {
                                                                                    } else {
                                                                                        phi_11288_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e1917_ = buf_r[_e1914_];
                                                                                    phi_3159_ = (_e1903_ + 1u);
                                                                                    phi_3162_ = (_e1905_ + (_e1908_ * (_e1912_ + _e1917_)));
                                                                                } else {
                                                                                    phi_3159_ = u32();
                                                                                    phi_3162_ = f32();
                                                                                }
                                                                                let _e1923_ = phi_3159_;
                                                                                let _e1925_ = phi_3162_;
                                                                                phi_3158_ = _e1923_;
                                                                                phi_3161_ = _e1925_;
                                                                                phi_11288_ = _e1741_;
                                                                                if !(_e1906_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e1928_ = phi_11288_;
                                                                            if _e1928_ {
                                                                                break;
                                                                            }
                                                                            let _e1930_ = local_49_;
                                                                            let _e1931_ = bitcast<u32>(_e1930_);
                                                                            let _e1932_ = (_e1931_ & 2139095040u);
                                                                            if (_e1932_ == 2139095040u) {
                                                                                phi_3207_ = true;
                                                                            } else {
                                                                                phi_3207_ = (_e1932_ == 0u);
                                                                            }
                                                                            let _e1936_ = phi_3207_;
                                                                            phi_11343_ = _e1928_;
                                                                            phi_3213_ = bitcast<f32>(select(_e1931_, 0u, _e1936_));
                                                                        }
                                                                        let _e1940_ = phi_11343_;
                                                                        let _e1942_ = phi_3213_;
                                                                        phi_11342_ = _e1940_;
                                                                        phi_3214_ = _e1942_;
                                                                    } else {
                                                                        phi_11342_ = _e1741_;
                                                                        phi_3214_ = 0f;
                                                                    }
                                                                    let _e1944_ = phi_11342_;
                                                                    let _e1946_ = phi_3214_;
                                                                    phi_11336_ = _e1944_;
                                                                    phi_3215_ = _e1946_;
                                                                }
                                                                let _e1948_ = phi_11336_;
                                                                let _e1950_ = phi_3215_;
                                                                phi_11330_ = _e1948_;
                                                                phi_3216_ = _e1950_;
                                                            }
                                                            let _e1952_ = phi_11330_;
                                                            let _e1954_ = phi_3216_;
                                                            phi_11326_ = _e1952_;
                                                            phi_3217_ = _e1954_;
                                                        }
                                                        let _e1956_ = phi_11326_;
                                                        let _e1958_ = phi_3217_;
                                                        phi_11325_ = _e1956_;
                                                        phi_3218_ = _e1958_;
                                                    }
                                                    let _e1960_ = phi_11325_;
                                                    let _e1962_ = phi_3218_;
                                                    phi_11324_ = _e1960_;
                                                    phi_3219_ = _e1962_;
                                                } else {
                                                    phi_11324_ = _e1741_;
                                                    phi_3219_ = f32();
                                                }
                                                let _e1964_ = phi_11324_;
                                                let _e1966_ = phi_3219_;
                                                let _e1968_ = select(_e1966_, 0f, select(true, _e1429_, _e1524_));
                                                if _e1524_ {
                                                    let _e1969_ = (_e1523_ + _e1434_);
                                                    let _e1970_ = (_e1969_ < _e143_);
                                                    if _e1970_ {
                                                        if (_e1432_ == 0u) {
                                                            let _e1972_ = (_e1969_ - _e1449_);
                                                            let _e1973_ = (_e1972_ < 320u);
                                                            if _e1973_ {
                                                                if _e1973_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e1975_ = buf_l[_e1972_];
                                                                let _e1976_ = bitcast<u32>(_e1975_);
                                                                let _e1977_ = (_e1976_ & 2139095040u);
                                                                if (_e1977_ == 2139095040u) {
                                                                    phi_3260_ = true;
                                                                } else {
                                                                    phi_3260_ = (_e1977_ == 0u);
                                                                }
                                                                let _e1981_ = phi_3260_;
                                                                phi_3266_ = bitcast<f32>(select(_e1976_, 0u, _e1981_));
                                                            } else {
                                                                phi_3266_ = 0f;
                                                            }
                                                            let _e1985_ = phi_3266_;
                                                            phi_11360_ = _e1964_;
                                                            phi_3551_ = _e1985_;
                                                        } else {
                                                            let _e1987_ = ((_e1969_ & 1u) != 0u);
                                                            if (_e1432_ == 1u) {
                                                                if _e1987_ {
                                                                    let _e1992_ = (((_e1969_ + 15u) >> bitcast<u32>(1i)) - _e1449_);
                                                                    if (_e1992_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e1995_ = buf_l[_e1992_];
                                                                    let _e1997_ = bitcast<u32>((0.5f * _e1995_));
                                                                    let _e1998_ = (_e1997_ & 2139095040u);
                                                                    if (_e1998_ == 2139095040u) {
                                                                        phi_3297_ = true;
                                                                    } else {
                                                                        phi_3297_ = (_e1998_ == 0u);
                                                                    }
                                                                    let _e2002_ = phi_3297_;
                                                                    phi_11365_ = _e1964_;
                                                                    phi_3361_ = bitcast<f32>(select(_e1997_, 0u, _e2002_));
                                                                } else {
                                                                    local_9_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                    let _e2007_ = ((_e1969_ >> bitcast<u32>(1i)) - _e1449_);
                                                                    phi_3306_ = 0u;
                                                                    phi_3309_ = 0f;
                                                                    loop {
                                                                        let _e2009_ = phi_3306_;
                                                                        let _e2011_ = phi_3309_;
                                                                        local_50_ = _e2011_;
                                                                        let _e2012_ = (_e2009_ < 8u);
                                                                        if _e2012_ {
                                                                            if _e2012_ {
                                                                            } else {
                                                                                phi_11351_ = true;
                                                                                break;
                                                                            }
                                                                            let _e2014_ = local_9_[_e2009_];
                                                                            let _e2015_ = (_e2007_ + _e2009_);
                                                                            if (_e2015_ < 320u) {
                                                                            } else {
                                                                                phi_11351_ = true;
                                                                                break;
                                                                            }
                                                                            let _e2018_ = buf_l[_e2015_];
                                                                            let _e2020_ = ((_e2007_ + 15u) - _e2009_);
                                                                            if (_e2020_ < 320u) {
                                                                            } else {
                                                                                phi_11351_ = true;
                                                                                break;
                                                                            }
                                                                            let _e2023_ = buf_l[_e2020_];
                                                                            phi_3307_ = (_e2009_ + 1u);
                                                                            phi_3310_ = (_e2011_ + (_e2014_ * (_e2018_ + _e2023_)));
                                                                        } else {
                                                                            phi_3307_ = u32();
                                                                            phi_3310_ = f32();
                                                                        }
                                                                        let _e2029_ = phi_3307_;
                                                                        let _e2031_ = phi_3310_;
                                                                        phi_3306_ = _e2029_;
                                                                        phi_3309_ = _e2031_;
                                                                        phi_11351_ = _e1964_;
                                                                        if !(_e2012_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e2034_ = phi_11351_;
                                                                    if _e2034_ {
                                                                        break;
                                                                    }
                                                                    let _e2036_ = local_50_;
                                                                    let _e2037_ = bitcast<u32>(_e2036_);
                                                                    let _e2038_ = (_e2037_ & 2139095040u);
                                                                    if (_e2038_ == 2139095040u) {
                                                                        phi_3355_ = true;
                                                                    } else {
                                                                        phi_3355_ = (_e2038_ == 0u);
                                                                    }
                                                                    let _e2042_ = phi_3355_;
                                                                    phi_11365_ = _e2034_;
                                                                    phi_3361_ = bitcast<f32>(select(_e2037_, 0u, _e2042_));
                                                                }
                                                                let _e2046_ = phi_11365_;
                                                                let _e2048_ = phi_3361_;
                                                                phi_11364_ = _e2046_;
                                                                phi_3550_ = _e2048_;
                                                            } else {
                                                                if (_e1432_ == 2u) {
                                                                    if _e1987_ {
                                                                        let _e2053_ = (((_e1969_ + 31u) >> bitcast<u32>(1i)) - _e1449_);
                                                                        if (_e2053_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e2056_ = buf_l[_e2053_];
                                                                        let _e2058_ = bitcast<u32>((0.5f * _e2056_));
                                                                        let _e2059_ = (_e2058_ & 2139095040u);
                                                                        if (_e2059_ == 2139095040u) {
                                                                            phi_3390_ = true;
                                                                        } else {
                                                                            phi_3390_ = (_e2059_ == 0u);
                                                                        }
                                                                        let _e2063_ = phi_3390_;
                                                                        phi_11371_ = _e1964_;
                                                                        phi_3454_ = bitcast<f32>(select(_e2058_, 0u, _e2063_));
                                                                    } else {
                                                                        local_10_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                        let _e2068_ = ((_e1969_ >> bitcast<u32>(1i)) - _e1449_);
                                                                        phi_3399_ = 0u;
                                                                        phi_3402_ = 0f;
                                                                        loop {
                                                                            let _e2070_ = phi_3399_;
                                                                            let _e2072_ = phi_3402_;
                                                                            local_51_ = _e2072_;
                                                                            let _e2073_ = (_e2070_ < 16u);
                                                                            if _e2073_ {
                                                                                if _e2073_ {
                                                                                } else {
                                                                                    phi_11348_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2075_ = local_10_[_e2070_];
                                                                                let _e2076_ = (_e2068_ + _e2070_);
                                                                                if (_e2076_ < 320u) {
                                                                                } else {
                                                                                    phi_11348_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2079_ = buf_l[_e2076_];
                                                                                let _e2081_ = ((_e2068_ + 31u) - _e2070_);
                                                                                if (_e2081_ < 320u) {
                                                                                } else {
                                                                                    phi_11348_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2084_ = buf_l[_e2081_];
                                                                                phi_3400_ = (_e2070_ + 1u);
                                                                                phi_3403_ = (_e2072_ + (_e2075_ * (_e2079_ + _e2084_)));
                                                                            } else {
                                                                                phi_3400_ = u32();
                                                                                phi_3403_ = f32();
                                                                            }
                                                                            let _e2090_ = phi_3400_;
                                                                            let _e2092_ = phi_3403_;
                                                                            phi_3399_ = _e2090_;
                                                                            phi_3402_ = _e2092_;
                                                                            phi_11348_ = _e1964_;
                                                                            if !(_e2073_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e2095_ = phi_11348_;
                                                                        if _e2095_ {
                                                                            break;
                                                                        }
                                                                        let _e2097_ = local_51_;
                                                                        let _e2098_ = bitcast<u32>(_e2097_);
                                                                        let _e2099_ = (_e2098_ & 2139095040u);
                                                                        if (_e2099_ == 2139095040u) {
                                                                            phi_3448_ = true;
                                                                        } else {
                                                                            phi_3448_ = (_e2099_ == 0u);
                                                                        }
                                                                        let _e2103_ = phi_3448_;
                                                                        phi_11371_ = _e2095_;
                                                                        phi_3454_ = bitcast<f32>(select(_e2098_, 0u, _e2103_));
                                                                    }
                                                                    let _e2107_ = phi_11371_;
                                                                    let _e2109_ = phi_3454_;
                                                                    phi_11370_ = _e2107_;
                                                                    phi_3549_ = _e2109_;
                                                                } else {
                                                                    if _e1433_ {
                                                                        if _e1987_ {
                                                                            let _e2113_ = (((_e1969_ + 11u) >> bitcast<u32>(1i)) - _e1449_);
                                                                            if (_e2113_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e2116_ = buf_l[_e2113_];
                                                                            let _e2118_ = bitcast<u32>((0.5f * _e2116_));
                                                                            let _e2119_ = (_e2118_ & 2139095040u);
                                                                            if (_e2119_ == 2139095040u) {
                                                                                phi_3483_ = true;
                                                                            } else {
                                                                                phi_3483_ = (_e2119_ == 0u);
                                                                            }
                                                                            let _e2123_ = phi_3483_;
                                                                            phi_11377_ = _e1964_;
                                                                            phi_3547_ = bitcast<f32>(select(_e2118_, 0u, _e2123_));
                                                                        } else {
                                                                            local_11_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                            let _e2128_ = ((_e1969_ >> bitcast<u32>(1i)) - _e1449_);
                                                                            phi_3492_ = 0u;
                                                                            phi_3495_ = 0f;
                                                                            loop {
                                                                                let _e2130_ = phi_3492_;
                                                                                let _e2132_ = phi_3495_;
                                                                                local_52_ = _e2132_;
                                                                                let _e2133_ = (_e2130_ < 6u);
                                                                                if _e2133_ {
                                                                                    if _e2133_ {
                                                                                    } else {
                                                                                        phi_11320_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e2135_ = local_11_[_e2130_];
                                                                                    let _e2136_ = (_e2128_ + _e2130_);
                                                                                    if (_e2136_ < 320u) {
                                                                                    } else {
                                                                                        phi_11320_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e2139_ = buf_l[_e2136_];
                                                                                    let _e2141_ = ((_e2128_ + 11u) - _e2130_);
                                                                                    if (_e2141_ < 320u) {
                                                                                    } else {
                                                                                        phi_11320_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e2144_ = buf_l[_e2141_];
                                                                                    phi_3493_ = (_e2130_ + 1u);
                                                                                    phi_3496_ = (_e2132_ + (_e2135_ * (_e2139_ + _e2144_)));
                                                                                } else {
                                                                                    phi_3493_ = u32();
                                                                                    phi_3496_ = f32();
                                                                                }
                                                                                let _e2150_ = phi_3493_;
                                                                                let _e2152_ = phi_3496_;
                                                                                phi_3492_ = _e2150_;
                                                                                phi_3495_ = _e2152_;
                                                                                phi_11320_ = _e1964_;
                                                                                if !(_e2133_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e2155_ = phi_11320_;
                                                                            if _e2155_ {
                                                                                break;
                                                                            }
                                                                            let _e2157_ = local_52_;
                                                                            let _e2158_ = bitcast<u32>(_e2157_);
                                                                            let _e2159_ = (_e2158_ & 2139095040u);
                                                                            if (_e2159_ == 2139095040u) {
                                                                                phi_3541_ = true;
                                                                            } else {
                                                                                phi_3541_ = (_e2159_ == 0u);
                                                                            }
                                                                            let _e2163_ = phi_3541_;
                                                                            phi_11377_ = _e2155_;
                                                                            phi_3547_ = bitcast<f32>(select(_e2158_, 0u, _e2163_));
                                                                        }
                                                                        let _e2167_ = phi_11377_;
                                                                        let _e2169_ = phi_3547_;
                                                                        phi_11376_ = _e2167_;
                                                                        phi_3548_ = _e2169_;
                                                                    } else {
                                                                        phi_11376_ = _e1964_;
                                                                        phi_3548_ = 0f;
                                                                    }
                                                                    let _e2171_ = phi_11376_;
                                                                    let _e2173_ = phi_3548_;
                                                                    phi_11370_ = _e2171_;
                                                                    phi_3549_ = _e2173_;
                                                                }
                                                                let _e2175_ = phi_11370_;
                                                                let _e2177_ = phi_3549_;
                                                                phi_11364_ = _e2175_;
                                                                phi_3550_ = _e2177_;
                                                            }
                                                            let _e2179_ = phi_11364_;
                                                            let _e2181_ = phi_3550_;
                                                            phi_11360_ = _e2179_;
                                                            phi_3551_ = _e2181_;
                                                        }
                                                        let _e2183_ = phi_11360_;
                                                        let _e2185_ = phi_3551_;
                                                        phi_11359_ = _e2183_;
                                                        phi_3552_ = _e2185_;
                                                    } else {
                                                        phi_11359_ = _e1964_;
                                                        phi_3552_ = f32();
                                                    }
                                                    let _e2187_ = phi_11359_;
                                                    let _e2189_ = phi_3552_;
                                                    phi_11358_ = _e2187_;
                                                    phi_3554_ = _e2189_;
                                                    phi_3555_ = select(true, false, _e1970_);
                                                } else {
                                                    phi_11358_ = _e1964_;
                                                    phi_3554_ = f32();
                                                    phi_3555_ = true;
                                                }
                                                let _e2192_ = phi_11358_;
                                                let _e2194_ = phi_3554_;
                                                let _e2196_ = phi_3555_;
                                                if _e1524_ {
                                                    if _e1429_ {
                                                        phi_11457_ = _e2192_;
                                                        phi_3892_ = f32();
                                                        phi_3893_ = true;
                                                    } else {
                                                        let _e2198_ = (_e1523_ + _e1434_);
                                                        let _e2199_ = (_e2198_ < _e143_);
                                                        if _e2199_ {
                                                            if (_e1432_ == 0u) {
                                                                let _e2201_ = (_e2198_ - _e1449_);
                                                                let _e2202_ = (_e2201_ < 320u);
                                                                if _e2202_ {
                                                                    if _e2202_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e2204_ = buf_r[_e2201_];
                                                                    let _e2205_ = bitcast<u32>(_e2204_);
                                                                    let _e2206_ = (_e2205_ & 2139095040u);
                                                                    if (_e2206_ == 2139095040u) {
                                                                        phi_3598_ = true;
                                                                    } else {
                                                                        phi_3598_ = (_e2206_ == 0u);
                                                                    }
                                                                    let _e2210_ = phi_3598_;
                                                                    phi_3604_ = bitcast<f32>(select(_e2205_, 0u, _e2210_));
                                                                } else {
                                                                    phi_3604_ = 0f;
                                                                }
                                                                let _e2214_ = phi_3604_;
                                                                phi_11459_ = _e2192_;
                                                                phi_3889_ = _e2214_;
                                                            } else {
                                                                let _e2216_ = ((_e2198_ & 1u) != 0u);
                                                                if (_e1432_ == 1u) {
                                                                    if _e2216_ {
                                                                        let _e2221_ = (((_e2198_ + 15u) >> bitcast<u32>(1i)) - _e1449_);
                                                                        if (_e2221_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e2224_ = buf_r[_e2221_];
                                                                        let _e2226_ = bitcast<u32>((0.5f * _e2224_));
                                                                        let _e2227_ = (_e2226_ & 2139095040u);
                                                                        if (_e2227_ == 2139095040u) {
                                                                            phi_3635_ = true;
                                                                        } else {
                                                                            phi_3635_ = (_e2227_ == 0u);
                                                                        }
                                                                        let _e2231_ = phi_3635_;
                                                                        phi_11464_ = _e2192_;
                                                                        phi_3699_ = bitcast<f32>(select(_e2226_, 0u, _e2231_));
                                                                    } else {
                                                                        local_6_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                        let _e2236_ = ((_e2198_ >> bitcast<u32>(1i)) - _e1449_);
                                                                        phi_3644_ = 0u;
                                                                        phi_3647_ = 0f;
                                                                        loop {
                                                                            let _e2238_ = phi_3644_;
                                                                            let _e2240_ = phi_3647_;
                                                                            local_53_ = _e2240_;
                                                                            let _e2241_ = (_e2238_ < 8u);
                                                                            if _e2241_ {
                                                                                if _e2241_ {
                                                                                } else {
                                                                                    phi_11385_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2243_ = local_6_[_e2238_];
                                                                                let _e2244_ = (_e2236_ + _e2238_);
                                                                                if (_e2244_ < 320u) {
                                                                                } else {
                                                                                    phi_11385_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2247_ = buf_r[_e2244_];
                                                                                let _e2249_ = ((_e2236_ + 15u) - _e2238_);
                                                                                if (_e2249_ < 320u) {
                                                                                } else {
                                                                                    phi_11385_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2252_ = buf_r[_e2249_];
                                                                                phi_3645_ = (_e2238_ + 1u);
                                                                                phi_3648_ = (_e2240_ + (_e2243_ * (_e2247_ + _e2252_)));
                                                                            } else {
                                                                                phi_3645_ = u32();
                                                                                phi_3648_ = f32();
                                                                            }
                                                                            let _e2258_ = phi_3645_;
                                                                            let _e2260_ = phi_3648_;
                                                                            phi_3644_ = _e2258_;
                                                                            phi_3647_ = _e2260_;
                                                                            phi_11385_ = _e2192_;
                                                                            if !(_e2241_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e2263_ = phi_11385_;
                                                                        if _e2263_ {
                                                                            break;
                                                                        }
                                                                        let _e2265_ = local_53_;
                                                                        let _e2266_ = bitcast<u32>(_e2265_);
                                                                        let _e2267_ = (_e2266_ & 2139095040u);
                                                                        if (_e2267_ == 2139095040u) {
                                                                            phi_3693_ = true;
                                                                        } else {
                                                                            phi_3693_ = (_e2267_ == 0u);
                                                                        }
                                                                        let _e2271_ = phi_3693_;
                                                                        phi_11464_ = _e2263_;
                                                                        phi_3699_ = bitcast<f32>(select(_e2266_, 0u, _e2271_));
                                                                    }
                                                                    let _e2275_ = phi_11464_;
                                                                    let _e2277_ = phi_3699_;
                                                                    phi_11463_ = _e2275_;
                                                                    phi_3888_ = _e2277_;
                                                                } else {
                                                                    if (_e1432_ == 2u) {
                                                                        if _e2216_ {
                                                                            let _e2282_ = (((_e2198_ + 31u) >> bitcast<u32>(1i)) - _e1449_);
                                                                            if (_e2282_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e2285_ = buf_r[_e2282_];
                                                                            let _e2287_ = bitcast<u32>((0.5f * _e2285_));
                                                                            let _e2288_ = (_e2287_ & 2139095040u);
                                                                            if (_e2288_ == 2139095040u) {
                                                                                phi_3728_ = true;
                                                                            } else {
                                                                                phi_3728_ = (_e2288_ == 0u);
                                                                            }
                                                                            let _e2292_ = phi_3728_;
                                                                            phi_11470_ = _e2192_;
                                                                            phi_3792_ = bitcast<f32>(select(_e2287_, 0u, _e2292_));
                                                                        } else {
                                                                            local_7_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                            let _e2297_ = ((_e2198_ >> bitcast<u32>(1i)) - _e1449_);
                                                                            phi_3737_ = 0u;
                                                                            phi_3740_ = 0f;
                                                                            loop {
                                                                                let _e2299_ = phi_3737_;
                                                                                let _e2301_ = phi_3740_;
                                                                                local_54_ = _e2301_;
                                                                                let _e2302_ = (_e2299_ < 16u);
                                                                                if _e2302_ {
                                                                                    if _e2302_ {
                                                                                    } else {
                                                                                        phi_11382_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e2304_ = local_7_[_e2299_];
                                                                                    let _e2305_ = (_e2297_ + _e2299_);
                                                                                    if (_e2305_ < 320u) {
                                                                                    } else {
                                                                                        phi_11382_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e2308_ = buf_r[_e2305_];
                                                                                    let _e2310_ = ((_e2297_ + 31u) - _e2299_);
                                                                                    if (_e2310_ < 320u) {
                                                                                    } else {
                                                                                        phi_11382_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e2313_ = buf_r[_e2310_];
                                                                                    phi_3738_ = (_e2299_ + 1u);
                                                                                    phi_3741_ = (_e2301_ + (_e2304_ * (_e2308_ + _e2313_)));
                                                                                } else {
                                                                                    phi_3738_ = u32();
                                                                                    phi_3741_ = f32();
                                                                                }
                                                                                let _e2319_ = phi_3738_;
                                                                                let _e2321_ = phi_3741_;
                                                                                phi_3737_ = _e2319_;
                                                                                phi_3740_ = _e2321_;
                                                                                phi_11382_ = _e2192_;
                                                                                if !(_e2302_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e2324_ = phi_11382_;
                                                                            if _e2324_ {
                                                                                break;
                                                                            }
                                                                            let _e2326_ = local_54_;
                                                                            let _e2327_ = bitcast<u32>(_e2326_);
                                                                            let _e2328_ = (_e2327_ & 2139095040u);
                                                                            if (_e2328_ == 2139095040u) {
                                                                                phi_3786_ = true;
                                                                            } else {
                                                                                phi_3786_ = (_e2328_ == 0u);
                                                                            }
                                                                            let _e2332_ = phi_3786_;
                                                                            phi_11470_ = _e2324_;
                                                                            phi_3792_ = bitcast<f32>(select(_e2327_, 0u, _e2332_));
                                                                        }
                                                                        let _e2336_ = phi_11470_;
                                                                        let _e2338_ = phi_3792_;
                                                                        phi_11469_ = _e2336_;
                                                                        phi_3887_ = _e2338_;
                                                                    } else {
                                                                        if _e1433_ {
                                                                            if _e2216_ {
                                                                                let _e2342_ = (((_e2198_ + 11u) >> bitcast<u32>(1i)) - _e1449_);
                                                                                if (_e2342_ < 320u) {
                                                                                } else {
                                                                                    break;
                                                                                }
                                                                                let _e2345_ = buf_r[_e2342_];
                                                                                let _e2347_ = bitcast<u32>((0.5f * _e2345_));
                                                                                let _e2348_ = (_e2347_ & 2139095040u);
                                                                                if (_e2348_ == 2139095040u) {
                                                                                    phi_3821_ = true;
                                                                                } else {
                                                                                    phi_3821_ = (_e2348_ == 0u);
                                                                                }
                                                                                let _e2352_ = phi_3821_;
                                                                                phi_11476_ = _e2192_;
                                                                                phi_3885_ = bitcast<f32>(select(_e2347_, 0u, _e2352_));
                                                                            } else {
                                                                                local_8_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                                let _e2357_ = ((_e2198_ >> bitcast<u32>(1i)) - _e1449_);
                                                                                phi_3830_ = 0u;
                                                                                phi_3833_ = 0f;
                                                                                loop {
                                                                                    let _e2359_ = phi_3830_;
                                                                                    let _e2361_ = phi_3833_;
                                                                                    local_55_ = _e2361_;
                                                                                    let _e2362_ = (_e2359_ < 6u);
                                                                                    if _e2362_ {
                                                                                        if _e2362_ {
                                                                                        } else {
                                                                                            phi_11354_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e2364_ = local_8_[_e2359_];
                                                                                        let _e2365_ = (_e2357_ + _e2359_);
                                                                                        if (_e2365_ < 320u) {
                                                                                        } else {
                                                                                            phi_11354_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e2368_ = buf_r[_e2365_];
                                                                                        let _e2370_ = ((_e2357_ + 11u) - _e2359_);
                                                                                        if (_e2370_ < 320u) {
                                                                                        } else {
                                                                                            phi_11354_ = true;
                                                                                            break;
                                                                                        }
                                                                                        let _e2373_ = buf_r[_e2370_];
                                                                                        phi_3831_ = (_e2359_ + 1u);
                                                                                        phi_3834_ = (_e2361_ + (_e2364_ * (_e2368_ + _e2373_)));
                                                                                    } else {
                                                                                        phi_3831_ = u32();
                                                                                        phi_3834_ = f32();
                                                                                    }
                                                                                    let _e2379_ = phi_3831_;
                                                                                    let _e2381_ = phi_3834_;
                                                                                    phi_3830_ = _e2379_;
                                                                                    phi_3833_ = _e2381_;
                                                                                    phi_11354_ = _e2192_;
                                                                                    if !(_e2362_) {
                                                                                        break;
                                                                                    }
                                                                                }
                                                                                let _e2384_ = phi_11354_;
                                                                                if _e2384_ {
                                                                                    break;
                                                                                }
                                                                                let _e2386_ = local_55_;
                                                                                let _e2387_ = bitcast<u32>(_e2386_);
                                                                                let _e2388_ = (_e2387_ & 2139095040u);
                                                                                if (_e2388_ == 2139095040u) {
                                                                                    phi_3879_ = true;
                                                                                } else {
                                                                                    phi_3879_ = (_e2388_ == 0u);
                                                                                }
                                                                                let _e2392_ = phi_3879_;
                                                                                phi_11476_ = _e2384_;
                                                                                phi_3885_ = bitcast<f32>(select(_e2387_, 0u, _e2392_));
                                                                            }
                                                                            let _e2396_ = phi_11476_;
                                                                            let _e2398_ = phi_3885_;
                                                                            phi_11475_ = _e2396_;
                                                                            phi_3886_ = _e2398_;
                                                                        } else {
                                                                            phi_11475_ = _e2192_;
                                                                            phi_3886_ = 0f;
                                                                        }
                                                                        let _e2400_ = phi_11475_;
                                                                        let _e2402_ = phi_3886_;
                                                                        phi_11469_ = _e2400_;
                                                                        phi_3887_ = _e2402_;
                                                                    }
                                                                    let _e2404_ = phi_11469_;
                                                                    let _e2406_ = phi_3887_;
                                                                    phi_11463_ = _e2404_;
                                                                    phi_3888_ = _e2406_;
                                                                }
                                                                let _e2408_ = phi_11463_;
                                                                let _e2410_ = phi_3888_;
                                                                phi_11459_ = _e2408_;
                                                                phi_3889_ = _e2410_;
                                                            }
                                                            let _e2412_ = phi_11459_;
                                                            let _e2414_ = phi_3889_;
                                                            phi_11458_ = _e2412_;
                                                            phi_3890_ = _e2414_;
                                                        } else {
                                                            phi_11458_ = _e2192_;
                                                            phi_3890_ = f32();
                                                        }
                                                        let _e2416_ = phi_11458_;
                                                        let _e2418_ = phi_3890_;
                                                        phi_11457_ = _e2416_;
                                                        phi_3892_ = _e2418_;
                                                        phi_3893_ = select(true, false, _e2199_);
                                                    }
                                                    let _e2421_ = phi_11457_;
                                                    let _e2423_ = phi_3892_;
                                                    let _e2425_ = phi_3893_;
                                                    phi_11456_ = _e2421_;
                                                    phi_3894_ = _e2423_;
                                                    phi_3895_ = _e2425_;
                                                } else {
                                                    phi_11456_ = _e2192_;
                                                    phi_3894_ = f32();
                                                    phi_3895_ = true;
                                                }
                                                let _e2427_ = phi_11456_;
                                                let _e2429_ = phi_3894_;
                                                let _e2431_ = phi_3895_;
                                                workgroupBarrier();
                                                let _e2433_ = (_e1444_ * 16u);
                                                let _e2434_ = (_e2433_ < _e130_);
                                                if _e2434_ {
                                                    if _e2434_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2437_ = readout_params.member[_e2433_];
                                                    phi_3912_ = _e2437_;
                                                } else {
                                                    phi_3912_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2439_ = phi_3912_;
                                                let _e2440_ = (_e2433_ + 1u);
                                                let _e2441_ = (_e2440_ < _e130_);
                                                if _e2441_ {
                                                    if _e2441_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2444_ = readout_params.member[_e2440_];
                                                    phi_3925_ = _e2444_;
                                                } else {
                                                    phi_3925_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2446_ = phi_3925_;
                                                let _e2447_ = (_e2433_ + 2u);
                                                let _e2448_ = (_e2447_ < _e130_);
                                                if _e2448_ {
                                                    if _e2448_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2451_ = readout_params.member[_e2447_];
                                                    phi_3938_ = _e2451_;
                                                } else {
                                                    phi_3938_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2453_ = phi_3938_;
                                                local_18_[0] = _e2439_;
                                                local_18_[1] = _e2446_;
                                                local_18_[2] = _e2453_;
                                                let _e2457_ = (_e2433_ + 3u);
                                                let _e2458_ = (_e2457_ < _e130_);
                                                if _e2458_ {
                                                    if _e2458_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2461_ = readout_params.member[_e2457_];
                                                    phi_3954_ = _e2461_;
                                                } else {
                                                    phi_3954_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2463_ = phi_3954_;
                                                let _e2464_ = (_e2433_ + 4u);
                                                let _e2465_ = (_e2464_ < _e130_);
                                                if _e2465_ {
                                                    if _e2465_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2468_ = readout_params.member[_e2464_];
                                                    phi_3967_ = _e2468_;
                                                } else {
                                                    phi_3967_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2470_ = phi_3967_;
                                                let _e2471_ = (_e2433_ + 5u);
                                                let _e2472_ = (_e2471_ < _e130_);
                                                if _e2472_ {
                                                    if _e2472_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2475_ = readout_params.member[_e2471_];
                                                    phi_3980_ = _e2475_;
                                                } else {
                                                    phi_3980_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2477_ = phi_3980_;
                                                let _e2478_ = (_e2433_ + 6u);
                                                let _e2479_ = (_e2478_ < _e130_);
                                                if _e2479_ {
                                                    if _e2479_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2482_ = readout_params.member[_e2478_];
                                                    phi_3993_ = _e2482_;
                                                } else {
                                                    phi_3993_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2484_ = phi_3993_;
                                                let _e2485_ = (_e2433_ + 7u);
                                                let _e2486_ = (_e2485_ < _e130_);
                                                if _e2486_ {
                                                    if _e2486_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2489_ = readout_params.member[_e2485_];
                                                    phi_4006_ = _e2489_;
                                                } else {
                                                    phi_4006_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2491_ = phi_4006_;
                                                let _e2492_ = (_e2433_ + 8u);
                                                let _e2493_ = (_e2492_ < _e130_);
                                                if _e2493_ {
                                                    if _e2493_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2496_ = readout_params.member[_e2492_];
                                                    phi_4019_ = _e2496_;
                                                } else {
                                                    phi_4019_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2498_ = phi_4019_;
                                                local_19_[0] = _e2484_;
                                                local_19_[1] = _e2491_;
                                                local_19_[2] = _e2498_;
                                                let _e2502_ = (_e2433_ + 9u);
                                                let _e2503_ = (_e2502_ < _e130_);
                                                if _e2503_ {
                                                    if _e2503_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2506_ = readout_params.member[_e2502_];
                                                    phi_4035_ = _e2506_;
                                                } else {
                                                    phi_4035_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2508_ = phi_4035_;
                                                let _e2509_ = (_e2433_ + 10u);
                                                let _e2510_ = (_e2509_ < _e130_);
                                                if _e2510_ {
                                                    if _e2510_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2513_ = readout_params.member[_e2509_];
                                                    phi_4048_ = _e2513_;
                                                } else {
                                                    phi_4048_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2515_ = phi_4048_;
                                                let _e2516_ = (_e2433_ + 11u);
                                                let _e2517_ = (_e2516_ < _e130_);
                                                if _e2517_ {
                                                    if _e2517_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2520_ = readout_params.member[_e2516_];
                                                    phi_4061_ = _e2520_;
                                                } else {
                                                    phi_4061_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2522_ = phi_4061_;
                                                let _e2523_ = (_e2433_ + 12u);
                                                let _e2524_ = (_e2523_ < _e130_);
                                                if _e2524_ {
                                                    if _e2524_ {
                                                    } else {
                                                        break;
                                                    }
                                                    let _e2527_ = readout_params.member[_e2523_];
                                                    phi_4074_ = _e2527_;
                                                } else {
                                                    phi_4074_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e2529_ = phi_4074_;
                                                let _e2531_ = bitcast<u32>(_e2529_.x);
                                                let _e2532_ = (_e2531_ & 2139095040u);
                                                if (_e2532_ == 2139095040u) {
                                                    phi_4086_ = true;
                                                } else {
                                                    phi_4086_ = (_e2532_ == 0u);
                                                }
                                                let _e2536_ = phi_4086_;
                                                let _e2538_ = bitcast<f32>(select(_e2531_, 0u, _e2536_));
                                                if _e1524_ {
                                                    let _e2539_ = (_e1444_ * _e143_);
                                                    let _e2541_ = ((_e2539_ + _e1523_) * _e1445_);
                                                    let _e2542_ = (_e2541_ < _e126_);
                                                    if _e2542_ {
                                                        if _e2542_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e2545_ = l2_taps.member[_e2541_];
                                                        phi_4113_ = _e2545_;
                                                    } else {
                                                        phi_4113_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e2547_ = phi_4113_;
                                                    let _e2548_ = (_e2541_ + 1u);
                                                    let _e2549_ = (_e2548_ < _e126_);
                                                    if _e2549_ {
                                                        if _e2549_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e2552_ = l2_taps.member[_e2548_];
                                                        phi_4126_ = _e2552_;
                                                    } else {
                                                        phi_4126_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e2554_ = phi_4126_;
                                                    let _e2555_ = (_e2541_ + 2u);
                                                    let _e2556_ = (_e2555_ < _e126_);
                                                    if _e2556_ {
                                                        if _e2556_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e2559_ = l2_taps.member[_e2555_];
                                                        phi_4139_ = _e2559_;
                                                    } else {
                                                        phi_4139_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e2561_ = phi_4139_;
                                                    let _e2562_ = (_e2541_ < _e128_);
                                                    if _e2562_ {
                                                        if _e2562_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e2565_ = l4_taps.member[_e2541_];
                                                        phi_4151_ = _e2565_;
                                                    } else {
                                                        phi_4151_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e2567_ = phi_4151_;
                                                    let _e2568_ = (_e2548_ < _e128_);
                                                    if _e2568_ {
                                                        if _e2568_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e2571_ = l4_taps.member[_e2548_];
                                                        phi_4164_ = _e2571_;
                                                    } else {
                                                        phi_4164_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e2573_ = phi_4164_;
                                                    let _e2574_ = (_e2555_ < _e128_);
                                                    if _e2574_ {
                                                        if _e2574_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e2577_ = l4_taps.member[_e2555_];
                                                        phi_4177_ = _e2577_;
                                                    } else {
                                                        phi_4177_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e2579_ = phi_4177_;
                                                    let _e2580_ = (_e1743_ * _e2538_);
                                                    let _e2581_ = (select(_e2194_, 0f, _e2196_) * _e2538_);
                                                    let _e2637_ = (_e1523_ >= _e1434_);
                                                    if _e2637_ {
                                                        let _e2640_ = ((_e2539_ + (_e1523_ - _e1434_)) * _e1445_);
                                                        let _e2641_ = (_e2640_ < _e126_);
                                                        if _e2641_ {
                                                            if _e2641_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2644_ = l2_taps.member[_e2640_];
                                                            phi_4254_ = _e2644_;
                                                        } else {
                                                            phi_4254_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2646_ = phi_4254_;
                                                        let _e2647_ = (_e2640_ + 1u);
                                                        let _e2648_ = (_e2647_ < _e126_);
                                                        if _e2648_ {
                                                            if _e2648_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2651_ = l2_taps.member[_e2647_];
                                                            phi_4267_ = _e2651_;
                                                        } else {
                                                            phi_4267_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2653_ = phi_4267_;
                                                        let _e2654_ = (_e2640_ + 2u);
                                                        let _e2655_ = (_e2654_ < _e126_);
                                                        if _e2655_ {
                                                            if _e2655_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2658_ = l2_taps.member[_e2654_];
                                                            phi_4280_ = _e2658_;
                                                        } else {
                                                            phi_4280_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2660_ = phi_4280_;
                                                        let _e2661_ = local_18_[0];
                                                        let _e2662_ = local_18_[1];
                                                        let _e2663_ = local_18_[2];
                                                        phi_4334_ = (((((_e2646_.x * _e2661_.x) + (_e2653_.x * _e2662_.x)) + (_e2660_.x * _e2663_.x)) + (((_e2646_.y * _e2661_.y) + (_e2653_.y * _e2662_.y)) + (_e2660_.y * _e2663_.y))) + ((((_e2646_.z * _e2661_.z) + (_e2653_.z * _e2662_.z)) + (_e2660_.z * _e2663_.z)) + (((_e2646_.w * _e2661_.w) + (_e2653_.w * _e2662_.w)) + (_e2660_.w * _e2663_.w))));
                                                    } else {
                                                        phi_4334_ = 0f;
                                                    }
                                                    let _e2712_ = phi_4334_;
                                                    let _e2714_ = (_e1743_ * (_e2712_ + (((((_e2567_.x * _e2463_.x) + (_e2573_.x * _e2470_.x)) + (_e2579_.x * _e2477_.x)) + (((_e2567_.y * _e2463_.y) + (_e2573_.y * _e2470_.y)) + (_e2579_.y * _e2477_.y))) + ((((_e2567_.z * _e2463_.z) + (_e2573_.z * _e2470_.z)) + (_e2579_.z * _e2477_.z)) + (((_e2567_.w * _e2463_.w) + (_e2573_.w * _e2470_.w)) + (_e2579_.w * _e2477_.w))))));
                                                    let _e2719_ = bitcast<u32>((_e2463_.x * _e2580_));
                                                    let _e2720_ = (_e2719_ & 2139095040u);
                                                    if (_e2720_ == 2139095040u) {
                                                        phi_4356_ = true;
                                                    } else {
                                                        phi_4356_ = (_e2720_ == 0u);
                                                    }
                                                    let _e2724_ = phi_4356_;
                                                    let _e2727_ = bitcast<u32>((_e2463_.y * _e2580_));
                                                    let _e2728_ = (_e2727_ & 2139095040u);
                                                    if (_e2728_ == 2139095040u) {
                                                        phi_4372_ = true;
                                                    } else {
                                                        phi_4372_ = (_e2728_ == 0u);
                                                    }
                                                    let _e2732_ = phi_4372_;
                                                    let _e2735_ = bitcast<u32>((_e2463_.z * _e2580_));
                                                    let _e2736_ = (_e2735_ & 2139095040u);
                                                    if (_e2736_ == 2139095040u) {
                                                        phi_4388_ = true;
                                                    } else {
                                                        phi_4388_ = (_e2736_ == 0u);
                                                    }
                                                    let _e2740_ = phi_4388_;
                                                    let _e2743_ = bitcast<u32>((_e2463_.w * _e2580_));
                                                    let _e2744_ = (_e2743_ & 2139095040u);
                                                    if (_e2744_ == 2139095040u) {
                                                        phi_4404_ = true;
                                                    } else {
                                                        phi_4404_ = (_e2744_ == 0u);
                                                    }
                                                    let _e2748_ = phi_4404_;
                                                    let _e2752_ = (_e2541_ < _e136_);
                                                    if _e2752_ {
                                                        if _e2752_ {
                                                        } else {
                                                            break;
                                                        }
                                                        l4_adj_out.member[_e2541_] = vec4<f32>(bitcast<f32>(select(_e2719_, 0u, _e2724_)), bitcast<f32>(select(_e2727_, 0u, _e2732_)), bitcast<f32>(select(_e2735_, 0u, _e2740_)), bitcast<f32>(select(_e2743_, 0u, _e2748_)));
                                                    }
                                                    let _e2759_ = bitcast<u32>((_e2470_.x * _e2580_));
                                                    let _e2760_ = (_e2759_ & 2139095040u);
                                                    if (_e2760_ == 2139095040u) {
                                                        phi_4440_ = true;
                                                    } else {
                                                        phi_4440_ = (_e2760_ == 0u);
                                                    }
                                                    let _e2764_ = phi_4440_;
                                                    let _e2767_ = bitcast<u32>((_e2470_.y * _e2580_));
                                                    let _e2768_ = (_e2767_ & 2139095040u);
                                                    if (_e2768_ == 2139095040u) {
                                                        phi_4456_ = true;
                                                    } else {
                                                        phi_4456_ = (_e2768_ == 0u);
                                                    }
                                                    let _e2772_ = phi_4456_;
                                                    let _e2775_ = bitcast<u32>((_e2470_.z * _e2580_));
                                                    let _e2776_ = (_e2775_ & 2139095040u);
                                                    if (_e2776_ == 2139095040u) {
                                                        phi_4472_ = true;
                                                    } else {
                                                        phi_4472_ = (_e2776_ == 0u);
                                                    }
                                                    let _e2780_ = phi_4472_;
                                                    let _e2783_ = bitcast<u32>((_e2470_.w * _e2580_));
                                                    let _e2784_ = (_e2783_ & 2139095040u);
                                                    if (_e2784_ == 2139095040u) {
                                                        phi_4488_ = true;
                                                    } else {
                                                        phi_4488_ = (_e2784_ == 0u);
                                                    }
                                                    let _e2788_ = phi_4488_;
                                                    let _e2792_ = (_e2548_ < _e136_);
                                                    if _e2792_ {
                                                        if _e2792_ {
                                                        } else {
                                                            break;
                                                        }
                                                        l4_adj_out.member[_e2548_] = vec4<f32>(bitcast<f32>(select(_e2759_, 0u, _e2764_)), bitcast<f32>(select(_e2767_, 0u, _e2772_)), bitcast<f32>(select(_e2775_, 0u, _e2780_)), bitcast<f32>(select(_e2783_, 0u, _e2788_)));
                                                    }
                                                    let _e2799_ = bitcast<u32>((_e2477_.x * _e2580_));
                                                    let _e2800_ = (_e2799_ & 2139095040u);
                                                    if (_e2800_ == 2139095040u) {
                                                        phi_4524_ = true;
                                                    } else {
                                                        phi_4524_ = (_e2800_ == 0u);
                                                    }
                                                    let _e2804_ = phi_4524_;
                                                    let _e2807_ = bitcast<u32>((_e2477_.y * _e2580_));
                                                    let _e2808_ = (_e2807_ & 2139095040u);
                                                    if (_e2808_ == 2139095040u) {
                                                        phi_4540_ = true;
                                                    } else {
                                                        phi_4540_ = (_e2808_ == 0u);
                                                    }
                                                    let _e2812_ = phi_4540_;
                                                    let _e2815_ = bitcast<u32>((_e2477_.z * _e2580_));
                                                    let _e2816_ = (_e2815_ & 2139095040u);
                                                    if (_e2816_ == 2139095040u) {
                                                        phi_4556_ = true;
                                                    } else {
                                                        phi_4556_ = (_e2816_ == 0u);
                                                    }
                                                    let _e2820_ = phi_4556_;
                                                    let _e2823_ = bitcast<u32>((_e2477_.w * _e2580_));
                                                    let _e2824_ = (_e2823_ & 2139095040u);
                                                    if (_e2824_ == 2139095040u) {
                                                        phi_4572_ = true;
                                                    } else {
                                                        phi_4572_ = (_e2824_ == 0u);
                                                    }
                                                    let _e2828_ = phi_4572_;
                                                    let _e2832_ = (_e2555_ < _e136_);
                                                    if _e2832_ {
                                                        if _e2832_ {
                                                        } else {
                                                            break;
                                                        }
                                                        l4_adj_out.member[_e2555_] = vec4<f32>(bitcast<f32>(select(_e2799_, 0u, _e2804_)), bitcast<f32>(select(_e2807_, 0u, _e2812_)), bitcast<f32>(select(_e2815_, 0u, _e2820_)), bitcast<f32>(select(_e2823_, 0u, _e2828_)));
                                                    }
                                                    phi_4590_ = 0u;
                                                    loop {
                                                        let _e2836_ = phi_4590_;
                                                        let _e2837_ = (_e2836_ < 3u);
                                                        if _e2837_ {
                                                            if _e2837_ {
                                                            } else {
                                                                phi_11388_ = true;
                                                                break;
                                                            }
                                                            let _e2839_ = local_18_[_e2836_];
                                                            let _e2848_ = bitcast<u32>((_e2839_.x * _e2581_));
                                                            let _e2849_ = (_e2848_ & 2139095040u);
                                                            if (_e2849_ == 2139095040u) {
                                                                phi_4624_ = true;
                                                            } else {
                                                                phi_4624_ = (_e2849_ == 0u);
                                                            }
                                                            let _e2853_ = phi_4624_;
                                                            let _e2856_ = bitcast<u32>((_e2839_.y * _e2581_));
                                                            let _e2857_ = (_e2856_ & 2139095040u);
                                                            if (_e2857_ == 2139095040u) {
                                                                phi_4640_ = true;
                                                            } else {
                                                                phi_4640_ = (_e2857_ == 0u);
                                                            }
                                                            let _e2861_ = phi_4640_;
                                                            let _e2864_ = bitcast<u32>((_e2839_.z * _e2581_));
                                                            let _e2865_ = (_e2864_ & 2139095040u);
                                                            if (_e2865_ == 2139095040u) {
                                                                phi_4656_ = true;
                                                            } else {
                                                                phi_4656_ = (_e2865_ == 0u);
                                                            }
                                                            let _e2869_ = phi_4656_;
                                                            let _e2872_ = bitcast<u32>((_e2839_.w * _e2581_));
                                                            let _e2873_ = (_e2872_ & 2139095040u);
                                                            if (_e2873_ == 2139095040u) {
                                                                phi_4672_ = true;
                                                            } else {
                                                                phi_4672_ = (_e2873_ == 0u);
                                                            }
                                                            let _e2877_ = phi_4672_;
                                                            let _e2881_ = ((_e2541_ + _e2836_) * 4u);
                                                            let _e2882_ = (_e2881_ < _e134_);
                                                            if _e2882_ {
                                                                if _e2882_ {
                                                                } else {
                                                                    phi_11388_ = true;
                                                                    break;
                                                                }
                                                                primary_out.member[_e2881_] = bitcast<f32>(select(_e2848_, 0u, _e2853_));
                                                            }
                                                            let _e2885_ = (_e2881_ + 1u);
                                                            let _e2886_ = (_e2885_ < _e134_);
                                                            if _e2886_ {
                                                                if _e2886_ {
                                                                } else {
                                                                    phi_11388_ = true;
                                                                    break;
                                                                }
                                                                primary_out.member[_e2885_] = bitcast<f32>(select(_e2856_, 0u, _e2861_));
                                                            }
                                                            let _e2889_ = (_e2881_ + 2u);
                                                            let _e2890_ = (_e2889_ < _e134_);
                                                            if _e2890_ {
                                                                if _e2890_ {
                                                                } else {
                                                                    phi_11388_ = true;
                                                                    break;
                                                                }
                                                                primary_out.member[_e2889_] = bitcast<f32>(select(_e2864_, 0u, _e2869_));
                                                            }
                                                            let _e2893_ = (_e2881_ + 3u);
                                                            let _e2894_ = (_e2893_ < _e134_);
                                                            if _e2894_ {
                                                                if _e2894_ {
                                                                } else {
                                                                    phi_11388_ = true;
                                                                    break;
                                                                }
                                                                primary_out.member[_e2893_] = bitcast<f32>(select(_e2872_, 0u, _e2877_));
                                                            }
                                                            phi_4591_ = (_e2836_ + 1u);
                                                        } else {
                                                            phi_4591_ = u32();
                                                        }
                                                        let _e2899_ = phi_4591_;
                                                        phi_4590_ = _e2899_;
                                                        phi_11388_ = _e2427_;
                                                        if !(_e2837_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e2902_ = phi_11388_;
                                                    if _e2902_ {
                                                        break;
                                                    }
                                                    if _e1429_ {
                                                        phi_11542_ = _e2902_;
                                                        phi_5354_ = _e2714_;
                                                        phi_5355_ = array<vec4<f32>, 3>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                                        phi_5356_ = array<vec4<f32>, 3>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                                    } else {
                                                        let _e2903_ = (_e2541_ + 3u);
                                                        let _e2904_ = (_e2903_ < _e126_);
                                                        if _e2904_ {
                                                            if _e2904_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2907_ = l2_taps.member[_e2903_];
                                                            phi_4739_ = _e2907_;
                                                        } else {
                                                            phi_4739_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2909_ = phi_4739_;
                                                        let _e2910_ = (_e2541_ + 4u);
                                                        let _e2911_ = (_e2910_ < _e126_);
                                                        if _e2911_ {
                                                            if _e2911_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2914_ = l2_taps.member[_e2910_];
                                                            phi_4752_ = _e2914_;
                                                        } else {
                                                            phi_4752_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2916_ = phi_4752_;
                                                        let _e2917_ = (_e2541_ + 5u);
                                                        let _e2918_ = (_e2917_ < _e126_);
                                                        if _e2918_ {
                                                            if _e2918_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2921_ = l2_taps.member[_e2917_];
                                                            phi_4765_ = _e2921_;
                                                        } else {
                                                            phi_4765_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2923_ = phi_4765_;
                                                        let _e2924_ = (_e2903_ < _e128_);
                                                        if _e2924_ {
                                                            if _e2924_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2927_ = l4_taps.member[_e2903_];
                                                            phi_4778_ = _e2927_;
                                                        } else {
                                                            phi_4778_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2929_ = phi_4778_;
                                                        let _e2930_ = (_e2910_ < _e128_);
                                                        if _e2930_ {
                                                            if _e2930_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2933_ = l4_taps.member[_e2910_];
                                                            phi_4791_ = _e2933_;
                                                        } else {
                                                            phi_4791_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2935_ = phi_4791_;
                                                        let _e2936_ = (_e2917_ < _e128_);
                                                        if _e2936_ {
                                                            if _e2936_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e2939_ = l4_taps.member[_e2917_];
                                                            phi_4804_ = _e2939_;
                                                        } else {
                                                            phi_4804_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e2941_ = phi_4804_;
                                                        let _e2942_ = (_e1968_ * _e2538_);
                                                        let _e2943_ = (select(_e2429_, 0f, _e2431_) * _e2538_);
                                                        if _e2637_ {
                                                            let _e3001_ = ((_e2539_ + (_e1523_ - _e1434_)) * _e1445_);
                                                            let _e3002_ = (_e3001_ + 3u);
                                                            let _e3003_ = (_e3002_ < _e126_);
                                                            if _e3003_ {
                                                                if _e3003_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e3006_ = l2_taps.member[_e3002_];
                                                                phi_4882_ = _e3006_;
                                                            } else {
                                                                phi_4882_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e3008_ = phi_4882_;
                                                            let _e3009_ = (_e3001_ + 4u);
                                                            let _e3010_ = (_e3009_ < _e126_);
                                                            if _e3010_ {
                                                                if _e3010_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e3013_ = l2_taps.member[_e3009_];
                                                                phi_4895_ = _e3013_;
                                                            } else {
                                                                phi_4895_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e3015_ = phi_4895_;
                                                            let _e3016_ = (_e3001_ + 5u);
                                                            let _e3017_ = (_e3016_ < _e126_);
                                                            if _e3017_ {
                                                                if _e3017_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e3020_ = l2_taps.member[_e3016_];
                                                                phi_4908_ = _e3020_;
                                                            } else {
                                                                phi_4908_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e3022_ = phi_4908_;
                                                            let _e3023_ = local_19_[0];
                                                            let _e3024_ = local_19_[1];
                                                            let _e3025_ = local_19_[2];
                                                            phi_4962_ = (((((_e3008_.x * _e3023_.x) + (_e3015_.x * _e3024_.x)) + (_e3022_.x * _e3025_.x)) + (((_e3008_.y * _e3023_.y) + (_e3015_.y * _e3024_.y)) + (_e3022_.y * _e3025_.y))) + ((((_e3008_.z * _e3023_.z) + (_e3015_.z * _e3024_.z)) + (_e3022_.z * _e3025_.z)) + (((_e3008_.w * _e3023_.w) + (_e3015_.w * _e3024_.w)) + (_e3022_.w * _e3025_.w))));
                                                        } else {
                                                            phi_4962_ = 0f;
                                                        }
                                                        let _e3074_ = phi_4962_;
                                                        let _e3082_ = bitcast<u32>((_e2508_.x * _e2942_));
                                                        let _e3083_ = (_e3082_ & 2139095040u);
                                                        if (_e3083_ == 2139095040u) {
                                                            phi_4985_ = true;
                                                        } else {
                                                            phi_4985_ = (_e3083_ == 0u);
                                                        }
                                                        let _e3087_ = phi_4985_;
                                                        let _e3090_ = bitcast<u32>((_e2508_.y * _e2942_));
                                                        let _e3091_ = (_e3090_ & 2139095040u);
                                                        if (_e3091_ == 2139095040u) {
                                                            phi_5001_ = true;
                                                        } else {
                                                            phi_5001_ = (_e3091_ == 0u);
                                                        }
                                                        let _e3095_ = phi_5001_;
                                                        let _e3098_ = bitcast<u32>((_e2508_.z * _e2942_));
                                                        let _e3099_ = (_e3098_ & 2139095040u);
                                                        if (_e3099_ == 2139095040u) {
                                                            phi_5017_ = true;
                                                        } else {
                                                            phi_5017_ = (_e3099_ == 0u);
                                                        }
                                                        let _e3103_ = phi_5017_;
                                                        let _e3106_ = bitcast<u32>((_e2508_.w * _e2942_));
                                                        let _e3107_ = (_e3106_ & 2139095040u);
                                                        if (_e3107_ == 2139095040u) {
                                                            phi_5033_ = true;
                                                        } else {
                                                            phi_5033_ = (_e3107_ == 0u);
                                                        }
                                                        let _e3111_ = phi_5033_;
                                                        let _e3115_ = (_e2903_ < _e136_);
                                                        if _e3115_ {
                                                            if _e3115_ {
                                                            } else {
                                                                break;
                                                            }
                                                            l4_adj_out.member[_e2903_] = vec4<f32>(bitcast<f32>(select(_e3082_, 0u, _e3087_)), bitcast<f32>(select(_e3090_, 0u, _e3095_)), bitcast<f32>(select(_e3098_, 0u, _e3103_)), bitcast<f32>(select(_e3106_, 0u, _e3111_)));
                                                        }
                                                        let _e3122_ = bitcast<u32>((_e2515_.x * _e2942_));
                                                        let _e3123_ = (_e3122_ & 2139095040u);
                                                        if (_e3123_ == 2139095040u) {
                                                            phi_5069_ = true;
                                                        } else {
                                                            phi_5069_ = (_e3123_ == 0u);
                                                        }
                                                        let _e3127_ = phi_5069_;
                                                        let _e3130_ = bitcast<u32>((_e2515_.y * _e2942_));
                                                        let _e3131_ = (_e3130_ & 2139095040u);
                                                        if (_e3131_ == 2139095040u) {
                                                            phi_5085_ = true;
                                                        } else {
                                                            phi_5085_ = (_e3131_ == 0u);
                                                        }
                                                        let _e3135_ = phi_5085_;
                                                        let _e3138_ = bitcast<u32>((_e2515_.z * _e2942_));
                                                        let _e3139_ = (_e3138_ & 2139095040u);
                                                        if (_e3139_ == 2139095040u) {
                                                            phi_5101_ = true;
                                                        } else {
                                                            phi_5101_ = (_e3139_ == 0u);
                                                        }
                                                        let _e3143_ = phi_5101_;
                                                        let _e3146_ = bitcast<u32>((_e2515_.w * _e2942_));
                                                        let _e3147_ = (_e3146_ & 2139095040u);
                                                        if (_e3147_ == 2139095040u) {
                                                            phi_5117_ = true;
                                                        } else {
                                                            phi_5117_ = (_e3147_ == 0u);
                                                        }
                                                        let _e3151_ = phi_5117_;
                                                        let _e3155_ = (_e2910_ < _e136_);
                                                        if _e3155_ {
                                                            if _e3155_ {
                                                            } else {
                                                                break;
                                                            }
                                                            l4_adj_out.member[_e2910_] = vec4<f32>(bitcast<f32>(select(_e3122_, 0u, _e3127_)), bitcast<f32>(select(_e3130_, 0u, _e3135_)), bitcast<f32>(select(_e3138_, 0u, _e3143_)), bitcast<f32>(select(_e3146_, 0u, _e3151_)));
                                                        }
                                                        let _e3162_ = bitcast<u32>((_e2522_.x * _e2942_));
                                                        let _e3163_ = (_e3162_ & 2139095040u);
                                                        if (_e3163_ == 2139095040u) {
                                                            phi_5153_ = true;
                                                        } else {
                                                            phi_5153_ = (_e3163_ == 0u);
                                                        }
                                                        let _e3167_ = phi_5153_;
                                                        let _e3170_ = bitcast<u32>((_e2522_.y * _e2942_));
                                                        let _e3171_ = (_e3170_ & 2139095040u);
                                                        if (_e3171_ == 2139095040u) {
                                                            phi_5169_ = true;
                                                        } else {
                                                            phi_5169_ = (_e3171_ == 0u);
                                                        }
                                                        let _e3175_ = phi_5169_;
                                                        let _e3178_ = bitcast<u32>((_e2522_.z * _e2942_));
                                                        let _e3179_ = (_e3178_ & 2139095040u);
                                                        if (_e3179_ == 2139095040u) {
                                                            phi_5185_ = true;
                                                        } else {
                                                            phi_5185_ = (_e3179_ == 0u);
                                                        }
                                                        let _e3183_ = phi_5185_;
                                                        let _e3186_ = bitcast<u32>((_e2522_.w * _e2942_));
                                                        let _e3187_ = (_e3186_ & 2139095040u);
                                                        if (_e3187_ == 2139095040u) {
                                                            phi_5201_ = true;
                                                        } else {
                                                            phi_5201_ = (_e3187_ == 0u);
                                                        }
                                                        let _e3191_ = phi_5201_;
                                                        let _e3195_ = (_e2917_ < _e136_);
                                                        if _e3195_ {
                                                            if _e3195_ {
                                                            } else {
                                                                break;
                                                            }
                                                            l4_adj_out.member[_e2917_] = vec4<f32>(bitcast<f32>(select(_e3162_, 0u, _e3167_)), bitcast<f32>(select(_e3170_, 0u, _e3175_)), bitcast<f32>(select(_e3178_, 0u, _e3183_)), bitcast<f32>(select(_e3186_, 0u, _e3191_)));
                                                        }
                                                        phi_5219_ = 0u;
                                                        loop {
                                                            let _e3199_ = phi_5219_;
                                                            let _e3200_ = (_e3199_ < 3u);
                                                            if _e3200_ {
                                                                if _e3200_ {
                                                                } else {
                                                                    phi_11481_ = true;
                                                                    break;
                                                                }
                                                                let _e3202_ = local_19_[_e3199_];
                                                                let _e3211_ = bitcast<u32>((_e3202_.x * _e2943_));
                                                                let _e3212_ = (_e3211_ & 2139095040u);
                                                                if (_e3212_ == 2139095040u) {
                                                                    phi_5253_ = true;
                                                                } else {
                                                                    phi_5253_ = (_e3212_ == 0u);
                                                                }
                                                                let _e3216_ = phi_5253_;
                                                                let _e3219_ = bitcast<u32>((_e3202_.y * _e2943_));
                                                                let _e3220_ = (_e3219_ & 2139095040u);
                                                                if (_e3220_ == 2139095040u) {
                                                                    phi_5269_ = true;
                                                                } else {
                                                                    phi_5269_ = (_e3220_ == 0u);
                                                                }
                                                                let _e3224_ = phi_5269_;
                                                                let _e3227_ = bitcast<u32>((_e3202_.z * _e2943_));
                                                                let _e3228_ = (_e3227_ & 2139095040u);
                                                                if (_e3228_ == 2139095040u) {
                                                                    phi_5285_ = true;
                                                                } else {
                                                                    phi_5285_ = (_e3228_ == 0u);
                                                                }
                                                                let _e3232_ = phi_5285_;
                                                                let _e3235_ = bitcast<u32>((_e3202_.w * _e2943_));
                                                                let _e3236_ = (_e3235_ & 2139095040u);
                                                                if (_e3236_ == 2139095040u) {
                                                                    phi_5301_ = true;
                                                                } else {
                                                                    phi_5301_ = (_e3236_ == 0u);
                                                                }
                                                                let _e3240_ = phi_5301_;
                                                                let _e3244_ = ((_e2903_ + _e3199_) * 4u);
                                                                let _e3245_ = (_e3244_ < _e134_);
                                                                if _e3245_ {
                                                                    if _e3245_ {
                                                                    } else {
                                                                        phi_11481_ = true;
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e3244_] = bitcast<f32>(select(_e3211_, 0u, _e3216_));
                                                                }
                                                                let _e3248_ = (_e3244_ + 1u);
                                                                let _e3249_ = (_e3248_ < _e134_);
                                                                if _e3249_ {
                                                                    if _e3249_ {
                                                                    } else {
                                                                        phi_11481_ = true;
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e3248_] = bitcast<f32>(select(_e3219_, 0u, _e3224_));
                                                                }
                                                                let _e3252_ = (_e3244_ + 2u);
                                                                let _e3253_ = (_e3252_ < _e134_);
                                                                if _e3253_ {
                                                                    if _e3253_ {
                                                                    } else {
                                                                        phi_11481_ = true;
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e3252_] = bitcast<f32>(select(_e3227_, 0u, _e3232_));
                                                                }
                                                                let _e3256_ = (_e3244_ + 3u);
                                                                let _e3257_ = (_e3256_ < _e134_);
                                                                if _e3257_ {
                                                                    if _e3257_ {
                                                                    } else {
                                                                        phi_11481_ = true;
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e3256_] = bitcast<f32>(select(_e3235_, 0u, _e3240_));
                                                                }
                                                                phi_5220_ = (_e3199_ + 1u);
                                                            } else {
                                                                phi_5220_ = u32();
                                                            }
                                                            let _e3262_ = phi_5220_;
                                                            phi_5219_ = _e3262_;
                                                            phi_11481_ = _e2902_;
                                                            if !(_e3200_) {
                                                                break;
                                                            }
                                                        }
                                                        let _e3265_ = phi_11481_;
                                                        if _e3265_ {
                                                            break;
                                                        }
                                                        phi_11542_ = _e3265_;
                                                        phi_5354_ = (_e2714_ + (_e1968_ * (_e3074_ + (((((_e2929_.x * _e2508_.x) + (_e2935_.x * _e2515_.x)) + (_e2941_.x * _e2522_.x)) + (((_e2929_.y * _e2508_.y) + (_e2935_.y * _e2515_.y)) + (_e2941_.y * _e2522_.y))) + ((((_e2929_.z * _e2508_.z) + (_e2935_.z * _e2515_.z)) + (_e2941_.z * _e2522_.z)) + (((_e2929_.w * _e2508_.w) + (_e2935_.w * _e2515_.w)) + (_e2941_.w * _e2522_.w)))))));
                                                        phi_5355_ = array<vec4<f32>, 3>((_e2929_ * _e2942_), (_e2935_ * _e2942_), (_e2941_ * _e2942_));
                                                        phi_5356_ = array<vec4<f32>, 3>((_e2909_ * _e2943_), (_e2916_ * _e2943_), (_e2923_ * _e2943_));
                                                    }
                                                    let _e3267_ = phi_11542_;
                                                    let _e3269_ = phi_5354_;
                                                    let _e3271_ = phi_5355_;
                                                    let _e3273_ = phi_5356_;
                                                    phi_11541_ = _e3267_;
                                                    phi_5357_ = _e3269_;
                                                    phi_5358_ = _e3271_;
                                                    phi_5359_ = _e3273_;
                                                    phi_5360_ = array<vec4<f32>, 3>((_e2567_ * _e2580_), (_e2573_ * _e2580_), (_e2579_ * _e2580_));
                                                    phi_5361_ = array<vec4<f32>, 3>((_e2547_ * _e2581_), (_e2554_ * _e2581_), (_e2561_ * _e2581_));
                                                } else {
                                                    phi_11541_ = _e2427_;
                                                    phi_5357_ = 0f;
                                                    phi_5358_ = array<vec4<f32>, 3>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                                    phi_5359_ = array<vec4<f32>, 3>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                                    phi_5360_ = array<vec4<f32>, 3>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                                    phi_5361_ = array<vec4<f32>, 3>(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                                }
                                                let _e3275_ = phi_11541_;
                                                let _e3277_ = phi_5357_;
                                                let _e3279_ = phi_5358_;
                                                let _e3281_ = phi_5359_;
                                                let _e3283_ = phi_5360_;
                                                let _e3285_ = phi_5361_;
                                                let _e3291_ = (((_e1444_ * ((_e143_ + 255u) >> bitcast<u32>(8i))) + _e123_.x) * 16u);
                                                let _e3295_ = (_e140_ & 255u);
                                                let _e3296_ = bitcast<u32>(_e3285_[0].x);
                                                let _e3297_ = (_e3296_ & 2139095040u);
                                                if (_e3297_ == 2139095040u) {
                                                    phi_5382_ = true;
                                                } else {
                                                    phi_5382_ = (_e3297_ == 0u);
                                                }
                                                let _e3301_ = phi_5382_;
                                                let _e3304_ = bitcast<u32>(_e3285_[0].y);
                                                let _e3305_ = (_e3304_ & 2139095040u);
                                                if (_e3305_ == 2139095040u) {
                                                    phi_5398_ = true;
                                                } else {
                                                    phi_5398_ = (_e3305_ == 0u);
                                                }
                                                let _e3309_ = phi_5398_;
                                                let _e3312_ = (_e3295_ < 320u);
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3295_] = bitcast<f32>(select(_e3296_, 0u, _e3301_));
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3295_] = bitcast<f32>(select(_e3304_, 0u, _e3309_));
                                                workgroupBarrier();
                                                phi_5417_ = 128u;
                                                loop {
                                                    let _e3316_ = phi_5417_;
                                                    let _e3317_ = (_e3316_ > 0u);
                                                    if _e3317_ {
                                                        if (_e3295_ < _e3316_) {
                                                            let _e3319_ = (_e3295_ + _e3316_);
                                                            let _e3320_ = (_e3319_ < 320u);
                                                            if _e3320_ {
                                                            } else {
                                                                phi_11533_ = true;
                                                                break;
                                                            }
                                                            let _e3322_ = buf_l[_e3319_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11533_ = true;
                                                                break;
                                                            }
                                                            let _e3323_ = buf_l[_e3295_];
                                                            buf_l[_e3295_] = (_e3323_ + _e3322_);
                                                            if _e3320_ {
                                                            } else {
                                                                phi_11533_ = true;
                                                                break;
                                                            }
                                                            let _e3326_ = buf_r[_e3319_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11533_ = true;
                                                                break;
                                                            }
                                                            let _e3327_ = buf_r[_e3295_];
                                                            buf_r[_e3295_] = (_e3327_ + _e3326_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_5418_ = (_e3316_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_5418_ = u32();
                                                    }
                                                    let _e3332_ = phi_5418_;
                                                    phi_5417_ = _e3332_;
                                                    phi_11533_ = _e3275_;
                                                    if !(_e3317_) {
                                                        break;
                                                    }
                                                }
                                                let _e3335_ = phi_11533_;
                                                if _e3335_ {
                                                    break;
                                                }
                                                let _e3337_ = buf_l[0];
                                                let _e3338_ = bitcast<u32>(_e3337_);
                                                let _e3339_ = (_e3338_ & 2139095040u);
                                                if (_e3339_ == 2139095040u) {
                                                    phi_5478_ = true;
                                                } else {
                                                    phi_5478_ = (_e3339_ == 0u);
                                                }
                                                let _e3343_ = phi_5478_;
                                                let _e3347_ = buf_r[0];
                                                let _e3348_ = bitcast<u32>(_e3347_);
                                                let _e3349_ = (_e3348_ & 2139095040u);
                                                if (_e3349_ == 2139095040u) {
                                                    phi_5496_ = true;
                                                } else {
                                                    phi_5496_ = (_e3349_ == 0u);
                                                }
                                                let _e3353_ = phi_5496_;
                                                workgroupBarrier();
                                                let _e3358_ = bitcast<u32>(_e3285_[0].z);
                                                let _e3359_ = (_e3358_ & 2139095040u);
                                                if (_e3359_ == 2139095040u) {
                                                    phi_5515_ = true;
                                                } else {
                                                    phi_5515_ = (_e3359_ == 0u);
                                                }
                                                let _e3363_ = phi_5515_;
                                                let _e3366_ = bitcast<u32>(_e3285_[0].w);
                                                let _e3367_ = (_e3366_ & 2139095040u);
                                                if (_e3367_ == 2139095040u) {
                                                    phi_5531_ = true;
                                                } else {
                                                    phi_5531_ = (_e3367_ == 0u);
                                                }
                                                let _e3371_ = phi_5531_;
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3295_] = bitcast<f32>(select(_e3358_, 0u, _e3363_));
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3295_] = bitcast<f32>(select(_e3366_, 0u, _e3371_));
                                                workgroupBarrier();
                                                phi_5550_ = 128u;
                                                loop {
                                                    let _e3375_ = phi_5550_;
                                                    let _e3376_ = (_e3375_ > 0u);
                                                    if _e3376_ {
                                                        if (_e3295_ < _e3375_) {
                                                            let _e3378_ = (_e3295_ + _e3375_);
                                                            let _e3379_ = (_e3378_ < 320u);
                                                            if _e3379_ {
                                                            } else {
                                                                phi_11543_ = true;
                                                                break;
                                                            }
                                                            let _e3381_ = buf_l[_e3378_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11543_ = true;
                                                                break;
                                                            }
                                                            let _e3382_ = buf_l[_e3295_];
                                                            buf_l[_e3295_] = (_e3382_ + _e3381_);
                                                            if _e3379_ {
                                                            } else {
                                                                phi_11543_ = true;
                                                                break;
                                                            }
                                                            let _e3385_ = buf_r[_e3378_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11543_ = true;
                                                                break;
                                                            }
                                                            let _e3386_ = buf_r[_e3295_];
                                                            buf_r[_e3295_] = (_e3386_ + _e3385_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_5551_ = (_e3375_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_5551_ = u32();
                                                    }
                                                    let _e3391_ = phi_5551_;
                                                    phi_5550_ = _e3391_;
                                                    phi_11543_ = _e3335_;
                                                    if !(_e3376_) {
                                                        break;
                                                    }
                                                }
                                                let _e3394_ = phi_11543_;
                                                if _e3394_ {
                                                    break;
                                                }
                                                let _e3395_ = buf_l[0];
                                                let _e3396_ = bitcast<u32>(_e3395_);
                                                let _e3397_ = (_e3396_ & 2139095040u);
                                                if (_e3397_ == 2139095040u) {
                                                    phi_5611_ = true;
                                                } else {
                                                    phi_5611_ = (_e3397_ == 0u);
                                                }
                                                let _e3401_ = phi_5611_;
                                                let _e3404_ = buf_r[0];
                                                let _e3405_ = bitcast<u32>(_e3404_);
                                                let _e3406_ = (_e3405_ & 2139095040u);
                                                if (_e3406_ == 2139095040u) {
                                                    phi_5629_ = true;
                                                } else {
                                                    phi_5629_ = (_e3406_ == 0u);
                                                }
                                                let _e3410_ = phi_5629_;
                                                workgroupBarrier();
                                                let _e3413_ = (_e140_ == 0u);
                                                if _e3413_ {
                                                    let _e3415_ = (_e3291_ < _e138_);
                                                    if _e3415_ {
                                                        if _e3415_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e3291_] = vec4<f32>(bitcast<f32>(select(_e3338_, 0u, _e3343_)), bitcast<f32>(select(_e3348_, 0u, _e3353_)), bitcast<f32>(select(_e3396_, 0u, _e3401_)), bitcast<f32>(select(_e3405_, 0u, _e3410_)));
                                                    }
                                                }
                                                let _e3419_ = (_e3291_ + 1u);
                                                let _e3422_ = bitcast<u32>(_e3285_[1].x);
                                                let _e3423_ = (_e3422_ & 2139095040u);
                                                if (_e3423_ == 2139095040u) {
                                                    phi_5665_ = true;
                                                } else {
                                                    phi_5665_ = (_e3423_ == 0u);
                                                }
                                                let _e3427_ = phi_5665_;
                                                let _e3430_ = bitcast<u32>(_e3285_[1].y);
                                                let _e3431_ = (_e3430_ & 2139095040u);
                                                if (_e3431_ == 2139095040u) {
                                                    phi_5681_ = true;
                                                } else {
                                                    phi_5681_ = (_e3431_ == 0u);
                                                }
                                                let _e3435_ = phi_5681_;
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3295_] = bitcast<f32>(select(_e3422_, 0u, _e3427_));
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3295_] = bitcast<f32>(select(_e3430_, 0u, _e3435_));
                                                workgroupBarrier();
                                                phi_5700_ = 128u;
                                                loop {
                                                    let _e3439_ = phi_5700_;
                                                    let _e3440_ = (_e3439_ > 0u);
                                                    if _e3440_ {
                                                        if (_e3295_ < _e3439_) {
                                                            let _e3442_ = (_e3295_ + _e3439_);
                                                            let _e3443_ = (_e3442_ < 320u);
                                                            if _e3443_ {
                                                            } else {
                                                                phi_11555_ = true;
                                                                break;
                                                            }
                                                            let _e3445_ = buf_l[_e3442_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11555_ = true;
                                                                break;
                                                            }
                                                            let _e3446_ = buf_l[_e3295_];
                                                            buf_l[_e3295_] = (_e3446_ + _e3445_);
                                                            if _e3443_ {
                                                            } else {
                                                                phi_11555_ = true;
                                                                break;
                                                            }
                                                            let _e3449_ = buf_r[_e3442_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11555_ = true;
                                                                break;
                                                            }
                                                            let _e3450_ = buf_r[_e3295_];
                                                            buf_r[_e3295_] = (_e3450_ + _e3449_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_5701_ = (_e3439_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_5701_ = u32();
                                                    }
                                                    let _e3455_ = phi_5701_;
                                                    phi_5700_ = _e3455_;
                                                    phi_11555_ = _e3394_;
                                                    if !(_e3440_) {
                                                        break;
                                                    }
                                                }
                                                let _e3458_ = phi_11555_;
                                                if _e3458_ {
                                                    break;
                                                }
                                                let _e3459_ = buf_l[0];
                                                let _e3460_ = bitcast<u32>(_e3459_);
                                                let _e3461_ = (_e3460_ & 2139095040u);
                                                if (_e3461_ == 2139095040u) {
                                                    phi_5761_ = true;
                                                } else {
                                                    phi_5761_ = (_e3461_ == 0u);
                                                }
                                                let _e3465_ = phi_5761_;
                                                let _e3468_ = buf_r[0];
                                                let _e3469_ = bitcast<u32>(_e3468_);
                                                let _e3470_ = (_e3469_ & 2139095040u);
                                                if (_e3470_ == 2139095040u) {
                                                    phi_5779_ = true;
                                                } else {
                                                    phi_5779_ = (_e3470_ == 0u);
                                                }
                                                let _e3474_ = phi_5779_;
                                                workgroupBarrier();
                                                let _e3479_ = bitcast<u32>(_e3285_[1].z);
                                                let _e3480_ = (_e3479_ & 2139095040u);
                                                if (_e3480_ == 2139095040u) {
                                                    phi_5798_ = true;
                                                } else {
                                                    phi_5798_ = (_e3480_ == 0u);
                                                }
                                                let _e3484_ = phi_5798_;
                                                let _e3487_ = bitcast<u32>(_e3285_[1].w);
                                                let _e3488_ = (_e3487_ & 2139095040u);
                                                if (_e3488_ == 2139095040u) {
                                                    phi_5814_ = true;
                                                } else {
                                                    phi_5814_ = (_e3488_ == 0u);
                                                }
                                                let _e3492_ = phi_5814_;
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3295_] = bitcast<f32>(select(_e3479_, 0u, _e3484_));
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3295_] = bitcast<f32>(select(_e3487_, 0u, _e3492_));
                                                workgroupBarrier();
                                                phi_5833_ = 128u;
                                                loop {
                                                    let _e3496_ = phi_5833_;
                                                    let _e3497_ = (_e3496_ > 0u);
                                                    if _e3497_ {
                                                        if (_e3295_ < _e3496_) {
                                                            let _e3499_ = (_e3295_ + _e3496_);
                                                            let _e3500_ = (_e3499_ < 320u);
                                                            if _e3500_ {
                                                            } else {
                                                                phi_11569_ = true;
                                                                break;
                                                            }
                                                            let _e3502_ = buf_l[_e3499_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11569_ = true;
                                                                break;
                                                            }
                                                            let _e3503_ = buf_l[_e3295_];
                                                            buf_l[_e3295_] = (_e3503_ + _e3502_);
                                                            if _e3500_ {
                                                            } else {
                                                                phi_11569_ = true;
                                                                break;
                                                            }
                                                            let _e3506_ = buf_r[_e3499_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11569_ = true;
                                                                break;
                                                            }
                                                            let _e3507_ = buf_r[_e3295_];
                                                            buf_r[_e3295_] = (_e3507_ + _e3506_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_5834_ = (_e3496_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_5834_ = u32();
                                                    }
                                                    let _e3512_ = phi_5834_;
                                                    phi_5833_ = _e3512_;
                                                    phi_11569_ = _e3458_;
                                                    if !(_e3497_) {
                                                        break;
                                                    }
                                                }
                                                let _e3515_ = phi_11569_;
                                                if _e3515_ {
                                                    break;
                                                }
                                                let _e3516_ = buf_l[0];
                                                let _e3517_ = bitcast<u32>(_e3516_);
                                                let _e3518_ = (_e3517_ & 2139095040u);
                                                if (_e3518_ == 2139095040u) {
                                                    phi_5894_ = true;
                                                } else {
                                                    phi_5894_ = (_e3518_ == 0u);
                                                }
                                                let _e3522_ = phi_5894_;
                                                let _e3525_ = buf_r[0];
                                                let _e3526_ = bitcast<u32>(_e3525_);
                                                let _e3527_ = (_e3526_ & 2139095040u);
                                                if (_e3527_ == 2139095040u) {
                                                    phi_5912_ = true;
                                                } else {
                                                    phi_5912_ = (_e3527_ == 0u);
                                                }
                                                let _e3531_ = phi_5912_;
                                                workgroupBarrier();
                                                if _e3413_ {
                                                    let _e3535_ = (_e3419_ < _e138_);
                                                    if _e3535_ {
                                                        if _e3535_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e3419_] = vec4<f32>(bitcast<f32>(select(_e3460_, 0u, _e3465_)), bitcast<f32>(select(_e3469_, 0u, _e3474_)), bitcast<f32>(select(_e3517_, 0u, _e3522_)), bitcast<f32>(select(_e3526_, 0u, _e3531_)));
                                                    }
                                                }
                                                let _e3539_ = (_e3291_ + 2u);
                                                let _e3542_ = bitcast<u32>(_e3285_[2].x);
                                                let _e3543_ = (_e3542_ & 2139095040u);
                                                if (_e3543_ == 2139095040u) {
                                                    phi_5948_ = true;
                                                } else {
                                                    phi_5948_ = (_e3543_ == 0u);
                                                }
                                                let _e3547_ = phi_5948_;
                                                let _e3550_ = bitcast<u32>(_e3285_[2].y);
                                                let _e3551_ = (_e3550_ & 2139095040u);
                                                if (_e3551_ == 2139095040u) {
                                                    phi_5964_ = true;
                                                } else {
                                                    phi_5964_ = (_e3551_ == 0u);
                                                }
                                                let _e3555_ = phi_5964_;
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3295_] = bitcast<f32>(select(_e3542_, 0u, _e3547_));
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3295_] = bitcast<f32>(select(_e3550_, 0u, _e3555_));
                                                workgroupBarrier();
                                                phi_5983_ = 128u;
                                                loop {
                                                    let _e3559_ = phi_5983_;
                                                    let _e3560_ = (_e3559_ > 0u);
                                                    if _e3560_ {
                                                        if (_e3295_ < _e3559_) {
                                                            let _e3562_ = (_e3295_ + _e3559_);
                                                            let _e3563_ = (_e3562_ < 320u);
                                                            if _e3563_ {
                                                            } else {
                                                                phi_11581_ = true;
                                                                break;
                                                            }
                                                            let _e3565_ = buf_l[_e3562_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11581_ = true;
                                                                break;
                                                            }
                                                            let _e3566_ = buf_l[_e3295_];
                                                            buf_l[_e3295_] = (_e3566_ + _e3565_);
                                                            if _e3563_ {
                                                            } else {
                                                                phi_11581_ = true;
                                                                break;
                                                            }
                                                            let _e3569_ = buf_r[_e3562_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11581_ = true;
                                                                break;
                                                            }
                                                            let _e3570_ = buf_r[_e3295_];
                                                            buf_r[_e3295_] = (_e3570_ + _e3569_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_5984_ = (_e3559_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_5984_ = u32();
                                                    }
                                                    let _e3575_ = phi_5984_;
                                                    phi_5983_ = _e3575_;
                                                    phi_11581_ = _e3515_;
                                                    if !(_e3560_) {
                                                        break;
                                                    }
                                                }
                                                let _e3578_ = phi_11581_;
                                                if _e3578_ {
                                                    break;
                                                }
                                                let _e3579_ = buf_l[0];
                                                let _e3580_ = bitcast<u32>(_e3579_);
                                                let _e3581_ = (_e3580_ & 2139095040u);
                                                if (_e3581_ == 2139095040u) {
                                                    phi_6044_ = true;
                                                } else {
                                                    phi_6044_ = (_e3581_ == 0u);
                                                }
                                                let _e3585_ = phi_6044_;
                                                let _e3588_ = buf_r[0];
                                                let _e3589_ = bitcast<u32>(_e3588_);
                                                let _e3590_ = (_e3589_ & 2139095040u);
                                                if (_e3590_ == 2139095040u) {
                                                    phi_6062_ = true;
                                                } else {
                                                    phi_6062_ = (_e3590_ == 0u);
                                                }
                                                let _e3594_ = phi_6062_;
                                                workgroupBarrier();
                                                let _e3599_ = bitcast<u32>(_e3285_[2].z);
                                                let _e3600_ = (_e3599_ & 2139095040u);
                                                if (_e3600_ == 2139095040u) {
                                                    phi_6081_ = true;
                                                } else {
                                                    phi_6081_ = (_e3600_ == 0u);
                                                }
                                                let _e3604_ = phi_6081_;
                                                let _e3607_ = bitcast<u32>(_e3285_[2].w);
                                                let _e3608_ = (_e3607_ & 2139095040u);
                                                if (_e3608_ == 2139095040u) {
                                                    phi_6097_ = true;
                                                } else {
                                                    phi_6097_ = (_e3608_ == 0u);
                                                }
                                                let _e3612_ = phi_6097_;
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3295_] = bitcast<f32>(select(_e3599_, 0u, _e3604_));
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3295_] = bitcast<f32>(select(_e3607_, 0u, _e3612_));
                                                workgroupBarrier();
                                                phi_6116_ = 128u;
                                                loop {
                                                    let _e3616_ = phi_6116_;
                                                    let _e3617_ = (_e3616_ > 0u);
                                                    if _e3617_ {
                                                        if (_e3295_ < _e3616_) {
                                                            let _e3619_ = (_e3295_ + _e3616_);
                                                            let _e3620_ = (_e3619_ < 320u);
                                                            if _e3620_ {
                                                            } else {
                                                                phi_11595_ = true;
                                                                break;
                                                            }
                                                            let _e3622_ = buf_l[_e3619_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11595_ = true;
                                                                break;
                                                            }
                                                            let _e3623_ = buf_l[_e3295_];
                                                            buf_l[_e3295_] = (_e3623_ + _e3622_);
                                                            if _e3620_ {
                                                            } else {
                                                                phi_11595_ = true;
                                                                break;
                                                            }
                                                            let _e3626_ = buf_r[_e3619_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11595_ = true;
                                                                break;
                                                            }
                                                            let _e3627_ = buf_r[_e3295_];
                                                            buf_r[_e3295_] = (_e3627_ + _e3626_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6117_ = (_e3616_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6117_ = u32();
                                                    }
                                                    let _e3632_ = phi_6117_;
                                                    phi_6116_ = _e3632_;
                                                    phi_11595_ = _e3578_;
                                                    if !(_e3617_) {
                                                        break;
                                                    }
                                                }
                                                let _e3635_ = phi_11595_;
                                                if _e3635_ {
                                                    break;
                                                }
                                                let _e3636_ = buf_l[0];
                                                let _e3637_ = bitcast<u32>(_e3636_);
                                                let _e3638_ = (_e3637_ & 2139095040u);
                                                if (_e3638_ == 2139095040u) {
                                                    phi_6177_ = true;
                                                } else {
                                                    phi_6177_ = (_e3638_ == 0u);
                                                }
                                                let _e3642_ = phi_6177_;
                                                let _e3645_ = buf_r[0];
                                                let _e3646_ = bitcast<u32>(_e3645_);
                                                let _e3647_ = (_e3646_ & 2139095040u);
                                                if (_e3647_ == 2139095040u) {
                                                    phi_6195_ = true;
                                                } else {
                                                    phi_6195_ = (_e3647_ == 0u);
                                                }
                                                let _e3651_ = phi_6195_;
                                                workgroupBarrier();
                                                if _e3413_ {
                                                    let _e3655_ = (_e3539_ < _e138_);
                                                    if _e3655_ {
                                                        if _e3655_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e3539_] = vec4<f32>(bitcast<f32>(select(_e3580_, 0u, _e3585_)), bitcast<f32>(select(_e3589_, 0u, _e3594_)), bitcast<f32>(select(_e3637_, 0u, _e3642_)), bitcast<f32>(select(_e3646_, 0u, _e3651_)));
                                                    }
                                                }
                                                let _e3659_ = (_e3291_ + 3u);
                                                let _e3662_ = bitcast<u32>(_e3283_[0].x);
                                                let _e3663_ = (_e3662_ & 2139095040u);
                                                if (_e3663_ == 2139095040u) {
                                                    phi_6231_ = true;
                                                } else {
                                                    phi_6231_ = (_e3663_ == 0u);
                                                }
                                                let _e3667_ = phi_6231_;
                                                let _e3670_ = bitcast<u32>(_e3283_[0].y);
                                                let _e3671_ = (_e3670_ & 2139095040u);
                                                if (_e3671_ == 2139095040u) {
                                                    phi_6247_ = true;
                                                } else {
                                                    phi_6247_ = (_e3671_ == 0u);
                                                }
                                                let _e3675_ = phi_6247_;
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3295_] = bitcast<f32>(select(_e3662_, 0u, _e3667_));
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3295_] = bitcast<f32>(select(_e3670_, 0u, _e3675_));
                                                workgroupBarrier();
                                                phi_6266_ = 128u;
                                                loop {
                                                    let _e3679_ = phi_6266_;
                                                    let _e3680_ = (_e3679_ > 0u);
                                                    if _e3680_ {
                                                        if (_e3295_ < _e3679_) {
                                                            let _e3682_ = (_e3295_ + _e3679_);
                                                            let _e3683_ = (_e3682_ < 320u);
                                                            if _e3683_ {
                                                            } else {
                                                                phi_11607_ = true;
                                                                break;
                                                            }
                                                            let _e3685_ = buf_l[_e3682_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11607_ = true;
                                                                break;
                                                            }
                                                            let _e3686_ = buf_l[_e3295_];
                                                            buf_l[_e3295_] = (_e3686_ + _e3685_);
                                                            if _e3683_ {
                                                            } else {
                                                                phi_11607_ = true;
                                                                break;
                                                            }
                                                            let _e3689_ = buf_r[_e3682_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11607_ = true;
                                                                break;
                                                            }
                                                            let _e3690_ = buf_r[_e3295_];
                                                            buf_r[_e3295_] = (_e3690_ + _e3689_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6267_ = (_e3679_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6267_ = u32();
                                                    }
                                                    let _e3695_ = phi_6267_;
                                                    phi_6266_ = _e3695_;
                                                    phi_11607_ = _e3635_;
                                                    if !(_e3680_) {
                                                        break;
                                                    }
                                                }
                                                let _e3698_ = phi_11607_;
                                                if _e3698_ {
                                                    break;
                                                }
                                                let _e3699_ = buf_l[0];
                                                let _e3700_ = bitcast<u32>(_e3699_);
                                                let _e3701_ = (_e3700_ & 2139095040u);
                                                if (_e3701_ == 2139095040u) {
                                                    phi_6327_ = true;
                                                } else {
                                                    phi_6327_ = (_e3701_ == 0u);
                                                }
                                                let _e3705_ = phi_6327_;
                                                let _e3708_ = buf_r[0];
                                                let _e3709_ = bitcast<u32>(_e3708_);
                                                let _e3710_ = (_e3709_ & 2139095040u);
                                                if (_e3710_ == 2139095040u) {
                                                    phi_6345_ = true;
                                                } else {
                                                    phi_6345_ = (_e3710_ == 0u);
                                                }
                                                let _e3714_ = phi_6345_;
                                                workgroupBarrier();
                                                let _e3719_ = bitcast<u32>(_e3283_[0].z);
                                                let _e3720_ = (_e3719_ & 2139095040u);
                                                if (_e3720_ == 2139095040u) {
                                                    phi_6364_ = true;
                                                } else {
                                                    phi_6364_ = (_e3720_ == 0u);
                                                }
                                                let _e3724_ = phi_6364_;
                                                let _e3727_ = bitcast<u32>(_e3283_[0].w);
                                                let _e3728_ = (_e3727_ & 2139095040u);
                                                if (_e3728_ == 2139095040u) {
                                                    phi_6380_ = true;
                                                } else {
                                                    phi_6380_ = (_e3728_ == 0u);
                                                }
                                                let _e3732_ = phi_6380_;
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3295_] = bitcast<f32>(select(_e3719_, 0u, _e3724_));
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3295_] = bitcast<f32>(select(_e3727_, 0u, _e3732_));
                                                workgroupBarrier();
                                                phi_6399_ = 128u;
                                                loop {
                                                    let _e3736_ = phi_6399_;
                                                    let _e3737_ = (_e3736_ > 0u);
                                                    if _e3737_ {
                                                        if (_e3295_ < _e3736_) {
                                                            let _e3739_ = (_e3295_ + _e3736_);
                                                            let _e3740_ = (_e3739_ < 320u);
                                                            if _e3740_ {
                                                            } else {
                                                                phi_11621_ = true;
                                                                break;
                                                            }
                                                            let _e3742_ = buf_l[_e3739_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11621_ = true;
                                                                break;
                                                            }
                                                            let _e3743_ = buf_l[_e3295_];
                                                            buf_l[_e3295_] = (_e3743_ + _e3742_);
                                                            if _e3740_ {
                                                            } else {
                                                                phi_11621_ = true;
                                                                break;
                                                            }
                                                            let _e3746_ = buf_r[_e3739_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11621_ = true;
                                                                break;
                                                            }
                                                            let _e3747_ = buf_r[_e3295_];
                                                            buf_r[_e3295_] = (_e3747_ + _e3746_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6400_ = (_e3736_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6400_ = u32();
                                                    }
                                                    let _e3752_ = phi_6400_;
                                                    phi_6399_ = _e3752_;
                                                    phi_11621_ = _e3698_;
                                                    if !(_e3737_) {
                                                        break;
                                                    }
                                                }
                                                let _e3755_ = phi_11621_;
                                                if _e3755_ {
                                                    break;
                                                }
                                                let _e3756_ = buf_l[0];
                                                let _e3757_ = bitcast<u32>(_e3756_);
                                                let _e3758_ = (_e3757_ & 2139095040u);
                                                if (_e3758_ == 2139095040u) {
                                                    phi_6460_ = true;
                                                } else {
                                                    phi_6460_ = (_e3758_ == 0u);
                                                }
                                                let _e3762_ = phi_6460_;
                                                let _e3765_ = buf_r[0];
                                                let _e3766_ = bitcast<u32>(_e3765_);
                                                let _e3767_ = (_e3766_ & 2139095040u);
                                                if (_e3767_ == 2139095040u) {
                                                    phi_6478_ = true;
                                                } else {
                                                    phi_6478_ = (_e3767_ == 0u);
                                                }
                                                let _e3771_ = phi_6478_;
                                                workgroupBarrier();
                                                if _e3413_ {
                                                    let _e3775_ = (_e3659_ < _e138_);
                                                    if _e3775_ {
                                                        if _e3775_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e3659_] = vec4<f32>(bitcast<f32>(select(_e3700_, 0u, _e3705_)), bitcast<f32>(select(_e3709_, 0u, _e3714_)), bitcast<f32>(select(_e3757_, 0u, _e3762_)), bitcast<f32>(select(_e3766_, 0u, _e3771_)));
                                                    }
                                                }
                                                let _e3779_ = (_e3291_ + 4u);
                                                let _e3782_ = bitcast<u32>(_e3283_[1].x);
                                                let _e3783_ = (_e3782_ & 2139095040u);
                                                if (_e3783_ == 2139095040u) {
                                                    phi_6514_ = true;
                                                } else {
                                                    phi_6514_ = (_e3783_ == 0u);
                                                }
                                                let _e3787_ = phi_6514_;
                                                let _e3790_ = bitcast<u32>(_e3283_[1].y);
                                                let _e3791_ = (_e3790_ & 2139095040u);
                                                if (_e3791_ == 2139095040u) {
                                                    phi_6530_ = true;
                                                } else {
                                                    phi_6530_ = (_e3791_ == 0u);
                                                }
                                                let _e3795_ = phi_6530_;
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3295_] = bitcast<f32>(select(_e3782_, 0u, _e3787_));
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3295_] = bitcast<f32>(select(_e3790_, 0u, _e3795_));
                                                workgroupBarrier();
                                                phi_6549_ = 128u;
                                                loop {
                                                    let _e3799_ = phi_6549_;
                                                    let _e3800_ = (_e3799_ > 0u);
                                                    if _e3800_ {
                                                        if (_e3295_ < _e3799_) {
                                                            let _e3802_ = (_e3295_ + _e3799_);
                                                            let _e3803_ = (_e3802_ < 320u);
                                                            if _e3803_ {
                                                            } else {
                                                                phi_11633_ = true;
                                                                break;
                                                            }
                                                            let _e3805_ = buf_l[_e3802_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11633_ = true;
                                                                break;
                                                            }
                                                            let _e3806_ = buf_l[_e3295_];
                                                            buf_l[_e3295_] = (_e3806_ + _e3805_);
                                                            if _e3803_ {
                                                            } else {
                                                                phi_11633_ = true;
                                                                break;
                                                            }
                                                            let _e3809_ = buf_r[_e3802_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11633_ = true;
                                                                break;
                                                            }
                                                            let _e3810_ = buf_r[_e3295_];
                                                            buf_r[_e3295_] = (_e3810_ + _e3809_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6550_ = (_e3799_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6550_ = u32();
                                                    }
                                                    let _e3815_ = phi_6550_;
                                                    phi_6549_ = _e3815_;
                                                    phi_11633_ = _e3755_;
                                                    if !(_e3800_) {
                                                        break;
                                                    }
                                                }
                                                let _e3818_ = phi_11633_;
                                                if _e3818_ {
                                                    break;
                                                }
                                                let _e3819_ = buf_l[0];
                                                let _e3820_ = bitcast<u32>(_e3819_);
                                                let _e3821_ = (_e3820_ & 2139095040u);
                                                if (_e3821_ == 2139095040u) {
                                                    phi_6610_ = true;
                                                } else {
                                                    phi_6610_ = (_e3821_ == 0u);
                                                }
                                                let _e3825_ = phi_6610_;
                                                let _e3828_ = buf_r[0];
                                                let _e3829_ = bitcast<u32>(_e3828_);
                                                let _e3830_ = (_e3829_ & 2139095040u);
                                                if (_e3830_ == 2139095040u) {
                                                    phi_6628_ = true;
                                                } else {
                                                    phi_6628_ = (_e3830_ == 0u);
                                                }
                                                let _e3834_ = phi_6628_;
                                                workgroupBarrier();
                                                let _e3839_ = bitcast<u32>(_e3283_[1].z);
                                                let _e3840_ = (_e3839_ & 2139095040u);
                                                if (_e3840_ == 2139095040u) {
                                                    phi_6647_ = true;
                                                } else {
                                                    phi_6647_ = (_e3840_ == 0u);
                                                }
                                                let _e3844_ = phi_6647_;
                                                let _e3847_ = bitcast<u32>(_e3283_[1].w);
                                                let _e3848_ = (_e3847_ & 2139095040u);
                                                if (_e3848_ == 2139095040u) {
                                                    phi_6663_ = true;
                                                } else {
                                                    phi_6663_ = (_e3848_ == 0u);
                                                }
                                                let _e3852_ = phi_6663_;
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3295_] = bitcast<f32>(select(_e3839_, 0u, _e3844_));
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3295_] = bitcast<f32>(select(_e3847_, 0u, _e3852_));
                                                workgroupBarrier();
                                                phi_6682_ = 128u;
                                                loop {
                                                    let _e3856_ = phi_6682_;
                                                    let _e3857_ = (_e3856_ > 0u);
                                                    if _e3857_ {
                                                        if (_e3295_ < _e3856_) {
                                                            let _e3859_ = (_e3295_ + _e3856_);
                                                            let _e3860_ = (_e3859_ < 320u);
                                                            if _e3860_ {
                                                            } else {
                                                                phi_11647_ = true;
                                                                break;
                                                            }
                                                            let _e3862_ = buf_l[_e3859_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11647_ = true;
                                                                break;
                                                            }
                                                            let _e3863_ = buf_l[_e3295_];
                                                            buf_l[_e3295_] = (_e3863_ + _e3862_);
                                                            if _e3860_ {
                                                            } else {
                                                                phi_11647_ = true;
                                                                break;
                                                            }
                                                            let _e3866_ = buf_r[_e3859_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11647_ = true;
                                                                break;
                                                            }
                                                            let _e3867_ = buf_r[_e3295_];
                                                            buf_r[_e3295_] = (_e3867_ + _e3866_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6683_ = (_e3856_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6683_ = u32();
                                                    }
                                                    let _e3872_ = phi_6683_;
                                                    phi_6682_ = _e3872_;
                                                    phi_11647_ = _e3818_;
                                                    if !(_e3857_) {
                                                        break;
                                                    }
                                                }
                                                let _e3875_ = phi_11647_;
                                                if _e3875_ {
                                                    break;
                                                }
                                                let _e3876_ = buf_l[0];
                                                let _e3877_ = bitcast<u32>(_e3876_);
                                                let _e3878_ = (_e3877_ & 2139095040u);
                                                if (_e3878_ == 2139095040u) {
                                                    phi_6743_ = true;
                                                } else {
                                                    phi_6743_ = (_e3878_ == 0u);
                                                }
                                                let _e3882_ = phi_6743_;
                                                let _e3885_ = buf_r[0];
                                                let _e3886_ = bitcast<u32>(_e3885_);
                                                let _e3887_ = (_e3886_ & 2139095040u);
                                                if (_e3887_ == 2139095040u) {
                                                    phi_6761_ = true;
                                                } else {
                                                    phi_6761_ = (_e3887_ == 0u);
                                                }
                                                let _e3891_ = phi_6761_;
                                                workgroupBarrier();
                                                if _e3413_ {
                                                    let _e3895_ = (_e3779_ < _e138_);
                                                    if _e3895_ {
                                                        if _e3895_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e3779_] = vec4<f32>(bitcast<f32>(select(_e3820_, 0u, _e3825_)), bitcast<f32>(select(_e3829_, 0u, _e3834_)), bitcast<f32>(select(_e3877_, 0u, _e3882_)), bitcast<f32>(select(_e3886_, 0u, _e3891_)));
                                                    }
                                                }
                                                let _e3899_ = (_e3291_ + 5u);
                                                let _e3902_ = bitcast<u32>(_e3283_[2].x);
                                                let _e3903_ = (_e3902_ & 2139095040u);
                                                if (_e3903_ == 2139095040u) {
                                                    phi_6797_ = true;
                                                } else {
                                                    phi_6797_ = (_e3903_ == 0u);
                                                }
                                                let _e3907_ = phi_6797_;
                                                let _e3910_ = bitcast<u32>(_e3283_[2].y);
                                                let _e3911_ = (_e3910_ & 2139095040u);
                                                if (_e3911_ == 2139095040u) {
                                                    phi_6813_ = true;
                                                } else {
                                                    phi_6813_ = (_e3911_ == 0u);
                                                }
                                                let _e3915_ = phi_6813_;
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3295_] = bitcast<f32>(select(_e3902_, 0u, _e3907_));
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3295_] = bitcast<f32>(select(_e3910_, 0u, _e3915_));
                                                workgroupBarrier();
                                                phi_6832_ = 128u;
                                                loop {
                                                    let _e3919_ = phi_6832_;
                                                    let _e3920_ = (_e3919_ > 0u);
                                                    if _e3920_ {
                                                        if (_e3295_ < _e3919_) {
                                                            let _e3922_ = (_e3295_ + _e3919_);
                                                            let _e3923_ = (_e3922_ < 320u);
                                                            if _e3923_ {
                                                            } else {
                                                                phi_11659_ = true;
                                                                break;
                                                            }
                                                            let _e3925_ = buf_l[_e3922_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11659_ = true;
                                                                break;
                                                            }
                                                            let _e3926_ = buf_l[_e3295_];
                                                            buf_l[_e3295_] = (_e3926_ + _e3925_);
                                                            if _e3923_ {
                                                            } else {
                                                                phi_11659_ = true;
                                                                break;
                                                            }
                                                            let _e3929_ = buf_r[_e3922_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11659_ = true;
                                                                break;
                                                            }
                                                            let _e3930_ = buf_r[_e3295_];
                                                            buf_r[_e3295_] = (_e3930_ + _e3929_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6833_ = (_e3919_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6833_ = u32();
                                                    }
                                                    let _e3935_ = phi_6833_;
                                                    phi_6832_ = _e3935_;
                                                    phi_11659_ = _e3875_;
                                                    if !(_e3920_) {
                                                        break;
                                                    }
                                                }
                                                let _e3938_ = phi_11659_;
                                                if _e3938_ {
                                                    break;
                                                }
                                                let _e3939_ = buf_l[0];
                                                let _e3940_ = bitcast<u32>(_e3939_);
                                                let _e3941_ = (_e3940_ & 2139095040u);
                                                if (_e3941_ == 2139095040u) {
                                                    phi_6893_ = true;
                                                } else {
                                                    phi_6893_ = (_e3941_ == 0u);
                                                }
                                                let _e3945_ = phi_6893_;
                                                let _e3948_ = buf_r[0];
                                                let _e3949_ = bitcast<u32>(_e3948_);
                                                let _e3950_ = (_e3949_ & 2139095040u);
                                                if (_e3950_ == 2139095040u) {
                                                    phi_6911_ = true;
                                                } else {
                                                    phi_6911_ = (_e3950_ == 0u);
                                                }
                                                let _e3954_ = phi_6911_;
                                                workgroupBarrier();
                                                let _e3959_ = bitcast<u32>(_e3283_[2].z);
                                                let _e3960_ = (_e3959_ & 2139095040u);
                                                if (_e3960_ == 2139095040u) {
                                                    phi_6930_ = true;
                                                } else {
                                                    phi_6930_ = (_e3960_ == 0u);
                                                }
                                                let _e3964_ = phi_6930_;
                                                let _e3967_ = bitcast<u32>(_e3283_[2].w);
                                                let _e3968_ = (_e3967_ & 2139095040u);
                                                if (_e3968_ == 2139095040u) {
                                                    phi_6946_ = true;
                                                } else {
                                                    phi_6946_ = (_e3968_ == 0u);
                                                }
                                                let _e3972_ = phi_6946_;
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3295_] = bitcast<f32>(select(_e3959_, 0u, _e3964_));
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3295_] = bitcast<f32>(select(_e3967_, 0u, _e3972_));
                                                workgroupBarrier();
                                                phi_6965_ = 128u;
                                                loop {
                                                    let _e3976_ = phi_6965_;
                                                    let _e3977_ = (_e3976_ > 0u);
                                                    if _e3977_ {
                                                        if (_e3295_ < _e3976_) {
                                                            let _e3979_ = (_e3295_ + _e3976_);
                                                            let _e3980_ = (_e3979_ < 320u);
                                                            if _e3980_ {
                                                            } else {
                                                                phi_11673_ = true;
                                                                break;
                                                            }
                                                            let _e3982_ = buf_l[_e3979_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11673_ = true;
                                                                break;
                                                            }
                                                            let _e3983_ = buf_l[_e3295_];
                                                            buf_l[_e3295_] = (_e3983_ + _e3982_);
                                                            if _e3980_ {
                                                            } else {
                                                                phi_11673_ = true;
                                                                break;
                                                            }
                                                            let _e3986_ = buf_r[_e3979_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11673_ = true;
                                                                break;
                                                            }
                                                            let _e3987_ = buf_r[_e3295_];
                                                            buf_r[_e3295_] = (_e3987_ + _e3986_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_6966_ = (_e3976_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_6966_ = u32();
                                                    }
                                                    let _e3992_ = phi_6966_;
                                                    phi_6965_ = _e3992_;
                                                    phi_11673_ = _e3938_;
                                                    if !(_e3977_) {
                                                        break;
                                                    }
                                                }
                                                let _e3995_ = phi_11673_;
                                                if _e3995_ {
                                                    break;
                                                }
                                                let _e3996_ = buf_l[0];
                                                let _e3997_ = bitcast<u32>(_e3996_);
                                                let _e3998_ = (_e3997_ & 2139095040u);
                                                if (_e3998_ == 2139095040u) {
                                                    phi_7026_ = true;
                                                } else {
                                                    phi_7026_ = (_e3998_ == 0u);
                                                }
                                                let _e4002_ = phi_7026_;
                                                let _e4005_ = buf_r[0];
                                                let _e4006_ = bitcast<u32>(_e4005_);
                                                let _e4007_ = (_e4006_ & 2139095040u);
                                                if (_e4007_ == 2139095040u) {
                                                    phi_7044_ = true;
                                                } else {
                                                    phi_7044_ = (_e4007_ == 0u);
                                                }
                                                let _e4011_ = phi_7044_;
                                                workgroupBarrier();
                                                if _e3413_ {
                                                    let _e4015_ = (_e3899_ < _e138_);
                                                    if _e4015_ {
                                                        if _e4015_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e3899_] = vec4<f32>(bitcast<f32>(select(_e3940_, 0u, _e3945_)), bitcast<f32>(select(_e3949_, 0u, _e3954_)), bitcast<f32>(select(_e3997_, 0u, _e4002_)), bitcast<f32>(select(_e4006_, 0u, _e4011_)));
                                                    }
                                                }
                                                if _e1429_ {
                                                    phi_11849_ = _e3995_;
                                                } else {
                                                    let _e4019_ = (_e3291_ + 6u);
                                                    let _e4022_ = bitcast<u32>(_e3281_[0].x);
                                                    let _e4023_ = (_e4022_ & 2139095040u);
                                                    if (_e4023_ == 2139095040u) {
                                                        phi_7083_ = true;
                                                    } else {
                                                        phi_7083_ = (_e4023_ == 0u);
                                                    }
                                                    let _e4027_ = phi_7083_;
                                                    let _e4030_ = bitcast<u32>(_e3281_[0].y);
                                                    let _e4031_ = (_e4030_ & 2139095040u);
                                                    if (_e4031_ == 2139095040u) {
                                                        phi_7099_ = true;
                                                    } else {
                                                        phi_7099_ = (_e4031_ == 0u);
                                                    }
                                                    let _e4035_ = phi_7099_;
                                                    if _e3312_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3295_] = bitcast<f32>(select(_e4022_, 0u, _e4027_));
                                                    if _e3312_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3295_] = bitcast<f32>(select(_e4030_, 0u, _e4035_));
                                                    workgroupBarrier();
                                                    phi_7118_ = 128u;
                                                    loop {
                                                        let _e4039_ = phi_7118_;
                                                        let _e4040_ = (_e4039_ > 0u);
                                                        if _e4040_ {
                                                            if (_e3295_ < _e4039_) {
                                                                let _e4042_ = (_e3295_ + _e4039_);
                                                                let _e4043_ = (_e4042_ < 320u);
                                                                if _e4043_ {
                                                                } else {
                                                                    phi_11685_ = true;
                                                                    break;
                                                                }
                                                                let _e4045_ = buf_l[_e4042_];
                                                                if _e3312_ {
                                                                } else {
                                                                    phi_11685_ = true;
                                                                    break;
                                                                }
                                                                let _e4046_ = buf_l[_e3295_];
                                                                buf_l[_e3295_] = (_e4046_ + _e4045_);
                                                                if _e4043_ {
                                                                } else {
                                                                    phi_11685_ = true;
                                                                    break;
                                                                }
                                                                let _e4049_ = buf_r[_e4042_];
                                                                if _e3312_ {
                                                                } else {
                                                                    phi_11685_ = true;
                                                                    break;
                                                                }
                                                                let _e4050_ = buf_r[_e3295_];
                                                                buf_r[_e3295_] = (_e4050_ + _e4049_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7119_ = (_e4039_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7119_ = u32();
                                                        }
                                                        let _e4055_ = phi_7119_;
                                                        phi_7118_ = _e4055_;
                                                        phi_11685_ = _e3995_;
                                                        if !(_e4040_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4058_ = phi_11685_;
                                                    if _e4058_ {
                                                        break;
                                                    }
                                                    let _e4059_ = buf_l[0];
                                                    let _e4060_ = bitcast<u32>(_e4059_);
                                                    let _e4061_ = (_e4060_ & 2139095040u);
                                                    if (_e4061_ == 2139095040u) {
                                                        phi_7179_ = true;
                                                    } else {
                                                        phi_7179_ = (_e4061_ == 0u);
                                                    }
                                                    let _e4065_ = phi_7179_;
                                                    let _e4068_ = buf_r[0];
                                                    let _e4069_ = bitcast<u32>(_e4068_);
                                                    let _e4070_ = (_e4069_ & 2139095040u);
                                                    if (_e4070_ == 2139095040u) {
                                                        phi_7197_ = true;
                                                    } else {
                                                        phi_7197_ = (_e4070_ == 0u);
                                                    }
                                                    let _e4074_ = phi_7197_;
                                                    workgroupBarrier();
                                                    let _e4079_ = bitcast<u32>(_e3281_[0].z);
                                                    let _e4080_ = (_e4079_ & 2139095040u);
                                                    if (_e4080_ == 2139095040u) {
                                                        phi_7216_ = true;
                                                    } else {
                                                        phi_7216_ = (_e4080_ == 0u);
                                                    }
                                                    let _e4084_ = phi_7216_;
                                                    let _e4087_ = bitcast<u32>(_e3281_[0].w);
                                                    let _e4088_ = (_e4087_ & 2139095040u);
                                                    if (_e4088_ == 2139095040u) {
                                                        phi_7232_ = true;
                                                    } else {
                                                        phi_7232_ = (_e4088_ == 0u);
                                                    }
                                                    let _e4092_ = phi_7232_;
                                                    if _e3312_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3295_] = bitcast<f32>(select(_e4079_, 0u, _e4084_));
                                                    if _e3312_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3295_] = bitcast<f32>(select(_e4087_, 0u, _e4092_));
                                                    workgroupBarrier();
                                                    phi_7251_ = 128u;
                                                    loop {
                                                        let _e4096_ = phi_7251_;
                                                        let _e4097_ = (_e4096_ > 0u);
                                                        if _e4097_ {
                                                            if (_e3295_ < _e4096_) {
                                                                let _e4099_ = (_e3295_ + _e4096_);
                                                                let _e4100_ = (_e4099_ < 320u);
                                                                if _e4100_ {
                                                                } else {
                                                                    phi_11699_ = true;
                                                                    break;
                                                                }
                                                                let _e4102_ = buf_l[_e4099_];
                                                                if _e3312_ {
                                                                } else {
                                                                    phi_11699_ = true;
                                                                    break;
                                                                }
                                                                let _e4103_ = buf_l[_e3295_];
                                                                buf_l[_e3295_] = (_e4103_ + _e4102_);
                                                                if _e4100_ {
                                                                } else {
                                                                    phi_11699_ = true;
                                                                    break;
                                                                }
                                                                let _e4106_ = buf_r[_e4099_];
                                                                if _e3312_ {
                                                                } else {
                                                                    phi_11699_ = true;
                                                                    break;
                                                                }
                                                                let _e4107_ = buf_r[_e3295_];
                                                                buf_r[_e3295_] = (_e4107_ + _e4106_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7252_ = (_e4096_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7252_ = u32();
                                                        }
                                                        let _e4112_ = phi_7252_;
                                                        phi_7251_ = _e4112_;
                                                        phi_11699_ = _e4058_;
                                                        if !(_e4097_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4115_ = phi_11699_;
                                                    if _e4115_ {
                                                        break;
                                                    }
                                                    let _e4116_ = buf_l[0];
                                                    let _e4117_ = bitcast<u32>(_e4116_);
                                                    let _e4118_ = (_e4117_ & 2139095040u);
                                                    if (_e4118_ == 2139095040u) {
                                                        phi_7312_ = true;
                                                    } else {
                                                        phi_7312_ = (_e4118_ == 0u);
                                                    }
                                                    let _e4122_ = phi_7312_;
                                                    let _e4125_ = buf_r[0];
                                                    let _e4126_ = bitcast<u32>(_e4125_);
                                                    let _e4127_ = (_e4126_ & 2139095040u);
                                                    if (_e4127_ == 2139095040u) {
                                                        phi_7330_ = true;
                                                    } else {
                                                        phi_7330_ = (_e4127_ == 0u);
                                                    }
                                                    let _e4131_ = phi_7330_;
                                                    workgroupBarrier();
                                                    if _e3413_ {
                                                        let _e4135_ = (_e4019_ < _e138_);
                                                        if _e4135_ {
                                                            if _e4135_ {
                                                            } else {
                                                                break;
                                                            }
                                                            weight_grads.member[_e4019_] = vec4<f32>(bitcast<f32>(select(_e4060_, 0u, _e4065_)), bitcast<f32>(select(_e4069_, 0u, _e4074_)), bitcast<f32>(select(_e4117_, 0u, _e4122_)), bitcast<f32>(select(_e4126_, 0u, _e4131_)));
                                                        }
                                                    }
                                                    let _e4139_ = (_e3291_ + 7u);
                                                    let _e4142_ = bitcast<u32>(_e3281_[1].x);
                                                    let _e4143_ = (_e4142_ & 2139095040u);
                                                    if (_e4143_ == 2139095040u) {
                                                        phi_7366_ = true;
                                                    } else {
                                                        phi_7366_ = (_e4143_ == 0u);
                                                    }
                                                    let _e4147_ = phi_7366_;
                                                    let _e4150_ = bitcast<u32>(_e3281_[1].y);
                                                    let _e4151_ = (_e4150_ & 2139095040u);
                                                    if (_e4151_ == 2139095040u) {
                                                        phi_7382_ = true;
                                                    } else {
                                                        phi_7382_ = (_e4151_ == 0u);
                                                    }
                                                    let _e4155_ = phi_7382_;
                                                    if _e3312_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3295_] = bitcast<f32>(select(_e4142_, 0u, _e4147_));
                                                    if _e3312_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3295_] = bitcast<f32>(select(_e4150_, 0u, _e4155_));
                                                    workgroupBarrier();
                                                    phi_7401_ = 128u;
                                                    loop {
                                                        let _e4159_ = phi_7401_;
                                                        let _e4160_ = (_e4159_ > 0u);
                                                        if _e4160_ {
                                                            if (_e3295_ < _e4159_) {
                                                                let _e4162_ = (_e3295_ + _e4159_);
                                                                let _e4163_ = (_e4162_ < 320u);
                                                                if _e4163_ {
                                                                } else {
                                                                    phi_11711_ = true;
                                                                    break;
                                                                }
                                                                let _e4165_ = buf_l[_e4162_];
                                                                if _e3312_ {
                                                                } else {
                                                                    phi_11711_ = true;
                                                                    break;
                                                                }
                                                                let _e4166_ = buf_l[_e3295_];
                                                                buf_l[_e3295_] = (_e4166_ + _e4165_);
                                                                if _e4163_ {
                                                                } else {
                                                                    phi_11711_ = true;
                                                                    break;
                                                                }
                                                                let _e4169_ = buf_r[_e4162_];
                                                                if _e3312_ {
                                                                } else {
                                                                    phi_11711_ = true;
                                                                    break;
                                                                }
                                                                let _e4170_ = buf_r[_e3295_];
                                                                buf_r[_e3295_] = (_e4170_ + _e4169_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7402_ = (_e4159_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7402_ = u32();
                                                        }
                                                        let _e4175_ = phi_7402_;
                                                        phi_7401_ = _e4175_;
                                                        phi_11711_ = _e4115_;
                                                        if !(_e4160_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4178_ = phi_11711_;
                                                    if _e4178_ {
                                                        break;
                                                    }
                                                    let _e4179_ = buf_l[0];
                                                    let _e4180_ = bitcast<u32>(_e4179_);
                                                    let _e4181_ = (_e4180_ & 2139095040u);
                                                    if (_e4181_ == 2139095040u) {
                                                        phi_7462_ = true;
                                                    } else {
                                                        phi_7462_ = (_e4181_ == 0u);
                                                    }
                                                    let _e4185_ = phi_7462_;
                                                    let _e4188_ = buf_r[0];
                                                    let _e4189_ = bitcast<u32>(_e4188_);
                                                    let _e4190_ = (_e4189_ & 2139095040u);
                                                    if (_e4190_ == 2139095040u) {
                                                        phi_7480_ = true;
                                                    } else {
                                                        phi_7480_ = (_e4190_ == 0u);
                                                    }
                                                    let _e4194_ = phi_7480_;
                                                    workgroupBarrier();
                                                    let _e4199_ = bitcast<u32>(_e3281_[1].z);
                                                    let _e4200_ = (_e4199_ & 2139095040u);
                                                    if (_e4200_ == 2139095040u) {
                                                        phi_7499_ = true;
                                                    } else {
                                                        phi_7499_ = (_e4200_ == 0u);
                                                    }
                                                    let _e4204_ = phi_7499_;
                                                    let _e4207_ = bitcast<u32>(_e3281_[1].w);
                                                    let _e4208_ = (_e4207_ & 2139095040u);
                                                    if (_e4208_ == 2139095040u) {
                                                        phi_7515_ = true;
                                                    } else {
                                                        phi_7515_ = (_e4208_ == 0u);
                                                    }
                                                    let _e4212_ = phi_7515_;
                                                    if _e3312_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3295_] = bitcast<f32>(select(_e4199_, 0u, _e4204_));
                                                    if _e3312_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3295_] = bitcast<f32>(select(_e4207_, 0u, _e4212_));
                                                    workgroupBarrier();
                                                    phi_7534_ = 128u;
                                                    loop {
                                                        let _e4216_ = phi_7534_;
                                                        let _e4217_ = (_e4216_ > 0u);
                                                        if _e4217_ {
                                                            if (_e3295_ < _e4216_) {
                                                                let _e4219_ = (_e3295_ + _e4216_);
                                                                let _e4220_ = (_e4219_ < 320u);
                                                                if _e4220_ {
                                                                } else {
                                                                    phi_11725_ = true;
                                                                    break;
                                                                }
                                                                let _e4222_ = buf_l[_e4219_];
                                                                if _e3312_ {
                                                                } else {
                                                                    phi_11725_ = true;
                                                                    break;
                                                                }
                                                                let _e4223_ = buf_l[_e3295_];
                                                                buf_l[_e3295_] = (_e4223_ + _e4222_);
                                                                if _e4220_ {
                                                                } else {
                                                                    phi_11725_ = true;
                                                                    break;
                                                                }
                                                                let _e4226_ = buf_r[_e4219_];
                                                                if _e3312_ {
                                                                } else {
                                                                    phi_11725_ = true;
                                                                    break;
                                                                }
                                                                let _e4227_ = buf_r[_e3295_];
                                                                buf_r[_e3295_] = (_e4227_ + _e4226_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7535_ = (_e4216_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7535_ = u32();
                                                        }
                                                        let _e4232_ = phi_7535_;
                                                        phi_7534_ = _e4232_;
                                                        phi_11725_ = _e4178_;
                                                        if !(_e4217_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4235_ = phi_11725_;
                                                    if _e4235_ {
                                                        break;
                                                    }
                                                    let _e4236_ = buf_l[0];
                                                    let _e4237_ = bitcast<u32>(_e4236_);
                                                    let _e4238_ = (_e4237_ & 2139095040u);
                                                    if (_e4238_ == 2139095040u) {
                                                        phi_7595_ = true;
                                                    } else {
                                                        phi_7595_ = (_e4238_ == 0u);
                                                    }
                                                    let _e4242_ = phi_7595_;
                                                    let _e4245_ = buf_r[0];
                                                    let _e4246_ = bitcast<u32>(_e4245_);
                                                    let _e4247_ = (_e4246_ & 2139095040u);
                                                    if (_e4247_ == 2139095040u) {
                                                        phi_7613_ = true;
                                                    } else {
                                                        phi_7613_ = (_e4247_ == 0u);
                                                    }
                                                    let _e4251_ = phi_7613_;
                                                    workgroupBarrier();
                                                    if _e3413_ {
                                                        let _e4255_ = (_e4139_ < _e138_);
                                                        if _e4255_ {
                                                            if _e4255_ {
                                                            } else {
                                                                break;
                                                            }
                                                            weight_grads.member[_e4139_] = vec4<f32>(bitcast<f32>(select(_e4180_, 0u, _e4185_)), bitcast<f32>(select(_e4189_, 0u, _e4194_)), bitcast<f32>(select(_e4237_, 0u, _e4242_)), bitcast<f32>(select(_e4246_, 0u, _e4251_)));
                                                        }
                                                    }
                                                    let _e4259_ = (_e3291_ + 8u);
                                                    let _e4262_ = bitcast<u32>(_e3281_[2].x);
                                                    let _e4263_ = (_e4262_ & 2139095040u);
                                                    if (_e4263_ == 2139095040u) {
                                                        phi_7649_ = true;
                                                    } else {
                                                        phi_7649_ = (_e4263_ == 0u);
                                                    }
                                                    let _e4267_ = phi_7649_;
                                                    let _e4270_ = bitcast<u32>(_e3281_[2].y);
                                                    let _e4271_ = (_e4270_ & 2139095040u);
                                                    if (_e4271_ == 2139095040u) {
                                                        phi_7665_ = true;
                                                    } else {
                                                        phi_7665_ = (_e4271_ == 0u);
                                                    }
                                                    let _e4275_ = phi_7665_;
                                                    if _e3312_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3295_] = bitcast<f32>(select(_e4262_, 0u, _e4267_));
                                                    if _e3312_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3295_] = bitcast<f32>(select(_e4270_, 0u, _e4275_));
                                                    workgroupBarrier();
                                                    phi_7684_ = 128u;
                                                    loop {
                                                        let _e4279_ = phi_7684_;
                                                        let _e4280_ = (_e4279_ > 0u);
                                                        if _e4280_ {
                                                            if (_e3295_ < _e4279_) {
                                                                let _e4282_ = (_e3295_ + _e4279_);
                                                                let _e4283_ = (_e4282_ < 320u);
                                                                if _e4283_ {
                                                                } else {
                                                                    phi_11737_ = true;
                                                                    break;
                                                                }
                                                                let _e4285_ = buf_l[_e4282_];
                                                                if _e3312_ {
                                                                } else {
                                                                    phi_11737_ = true;
                                                                    break;
                                                                }
                                                                let _e4286_ = buf_l[_e3295_];
                                                                buf_l[_e3295_] = (_e4286_ + _e4285_);
                                                                if _e4283_ {
                                                                } else {
                                                                    phi_11737_ = true;
                                                                    break;
                                                                }
                                                                let _e4289_ = buf_r[_e4282_];
                                                                if _e3312_ {
                                                                } else {
                                                                    phi_11737_ = true;
                                                                    break;
                                                                }
                                                                let _e4290_ = buf_r[_e3295_];
                                                                buf_r[_e3295_] = (_e4290_ + _e4289_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7685_ = (_e4279_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7685_ = u32();
                                                        }
                                                        let _e4295_ = phi_7685_;
                                                        phi_7684_ = _e4295_;
                                                        phi_11737_ = _e4235_;
                                                        if !(_e4280_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4298_ = phi_11737_;
                                                    if _e4298_ {
                                                        break;
                                                    }
                                                    let _e4299_ = buf_l[0];
                                                    let _e4300_ = bitcast<u32>(_e4299_);
                                                    let _e4301_ = (_e4300_ & 2139095040u);
                                                    if (_e4301_ == 2139095040u) {
                                                        phi_7745_ = true;
                                                    } else {
                                                        phi_7745_ = (_e4301_ == 0u);
                                                    }
                                                    let _e4305_ = phi_7745_;
                                                    let _e4308_ = buf_r[0];
                                                    let _e4309_ = bitcast<u32>(_e4308_);
                                                    let _e4310_ = (_e4309_ & 2139095040u);
                                                    if (_e4310_ == 2139095040u) {
                                                        phi_7763_ = true;
                                                    } else {
                                                        phi_7763_ = (_e4310_ == 0u);
                                                    }
                                                    let _e4314_ = phi_7763_;
                                                    workgroupBarrier();
                                                    let _e4319_ = bitcast<u32>(_e3281_[2].z);
                                                    let _e4320_ = (_e4319_ & 2139095040u);
                                                    if (_e4320_ == 2139095040u) {
                                                        phi_7782_ = true;
                                                    } else {
                                                        phi_7782_ = (_e4320_ == 0u);
                                                    }
                                                    let _e4324_ = phi_7782_;
                                                    let _e4327_ = bitcast<u32>(_e3281_[2].w);
                                                    let _e4328_ = (_e4327_ & 2139095040u);
                                                    if (_e4328_ == 2139095040u) {
                                                        phi_7798_ = true;
                                                    } else {
                                                        phi_7798_ = (_e4328_ == 0u);
                                                    }
                                                    let _e4332_ = phi_7798_;
                                                    if _e3312_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3295_] = bitcast<f32>(select(_e4319_, 0u, _e4324_));
                                                    if _e3312_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3295_] = bitcast<f32>(select(_e4327_, 0u, _e4332_));
                                                    workgroupBarrier();
                                                    phi_7817_ = 128u;
                                                    loop {
                                                        let _e4336_ = phi_7817_;
                                                        let _e4337_ = (_e4336_ > 0u);
                                                        if _e4337_ {
                                                            if (_e3295_ < _e4336_) {
                                                                let _e4339_ = (_e3295_ + _e4336_);
                                                                let _e4340_ = (_e4339_ < 320u);
                                                                if _e4340_ {
                                                                } else {
                                                                    phi_11751_ = true;
                                                                    break;
                                                                }
                                                                let _e4342_ = buf_l[_e4339_];
                                                                if _e3312_ {
                                                                } else {
                                                                    phi_11751_ = true;
                                                                    break;
                                                                }
                                                                let _e4343_ = buf_l[_e3295_];
                                                                buf_l[_e3295_] = (_e4343_ + _e4342_);
                                                                if _e4340_ {
                                                                } else {
                                                                    phi_11751_ = true;
                                                                    break;
                                                                }
                                                                let _e4346_ = buf_r[_e4339_];
                                                                if _e3312_ {
                                                                } else {
                                                                    phi_11751_ = true;
                                                                    break;
                                                                }
                                                                let _e4347_ = buf_r[_e3295_];
                                                                buf_r[_e3295_] = (_e4347_ + _e4346_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7818_ = (_e4336_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7818_ = u32();
                                                        }
                                                        let _e4352_ = phi_7818_;
                                                        phi_7817_ = _e4352_;
                                                        phi_11751_ = _e4298_;
                                                        if !(_e4337_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4355_ = phi_11751_;
                                                    if _e4355_ {
                                                        break;
                                                    }
                                                    let _e4356_ = buf_l[0];
                                                    let _e4357_ = bitcast<u32>(_e4356_);
                                                    let _e4358_ = (_e4357_ & 2139095040u);
                                                    if (_e4358_ == 2139095040u) {
                                                        phi_7878_ = true;
                                                    } else {
                                                        phi_7878_ = (_e4358_ == 0u);
                                                    }
                                                    let _e4362_ = phi_7878_;
                                                    let _e4365_ = buf_r[0];
                                                    let _e4366_ = bitcast<u32>(_e4365_);
                                                    let _e4367_ = (_e4366_ & 2139095040u);
                                                    if (_e4367_ == 2139095040u) {
                                                        phi_7896_ = true;
                                                    } else {
                                                        phi_7896_ = (_e4367_ == 0u);
                                                    }
                                                    let _e4371_ = phi_7896_;
                                                    workgroupBarrier();
                                                    if _e3413_ {
                                                        let _e4375_ = (_e4259_ < _e138_);
                                                        if _e4375_ {
                                                            if _e4375_ {
                                                            } else {
                                                                break;
                                                            }
                                                            weight_grads.member[_e4259_] = vec4<f32>(bitcast<f32>(select(_e4300_, 0u, _e4305_)), bitcast<f32>(select(_e4309_, 0u, _e4314_)), bitcast<f32>(select(_e4357_, 0u, _e4362_)), bitcast<f32>(select(_e4366_, 0u, _e4371_)));
                                                        }
                                                    }
                                                    let _e4379_ = (_e3291_ + 9u);
                                                    let _e4382_ = bitcast<u32>(_e3279_[0].x);
                                                    let _e4383_ = (_e4382_ & 2139095040u);
                                                    if (_e4383_ == 2139095040u) {
                                                        phi_7932_ = true;
                                                    } else {
                                                        phi_7932_ = (_e4383_ == 0u);
                                                    }
                                                    let _e4387_ = phi_7932_;
                                                    let _e4390_ = bitcast<u32>(_e3279_[0].y);
                                                    let _e4391_ = (_e4390_ & 2139095040u);
                                                    if (_e4391_ == 2139095040u) {
                                                        phi_7948_ = true;
                                                    } else {
                                                        phi_7948_ = (_e4391_ == 0u);
                                                    }
                                                    let _e4395_ = phi_7948_;
                                                    if _e3312_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3295_] = bitcast<f32>(select(_e4382_, 0u, _e4387_));
                                                    if _e3312_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3295_] = bitcast<f32>(select(_e4390_, 0u, _e4395_));
                                                    workgroupBarrier();
                                                    phi_7967_ = 128u;
                                                    loop {
                                                        let _e4399_ = phi_7967_;
                                                        let _e4400_ = (_e4399_ > 0u);
                                                        if _e4400_ {
                                                            if (_e3295_ < _e4399_) {
                                                                let _e4402_ = (_e3295_ + _e4399_);
                                                                let _e4403_ = (_e4402_ < 320u);
                                                                if _e4403_ {
                                                                } else {
                                                                    phi_11763_ = true;
                                                                    break;
                                                                }
                                                                let _e4405_ = buf_l[_e4402_];
                                                                if _e3312_ {
                                                                } else {
                                                                    phi_11763_ = true;
                                                                    break;
                                                                }
                                                                let _e4406_ = buf_l[_e3295_];
                                                                buf_l[_e3295_] = (_e4406_ + _e4405_);
                                                                if _e4403_ {
                                                                } else {
                                                                    phi_11763_ = true;
                                                                    break;
                                                                }
                                                                let _e4409_ = buf_r[_e4402_];
                                                                if _e3312_ {
                                                                } else {
                                                                    phi_11763_ = true;
                                                                    break;
                                                                }
                                                                let _e4410_ = buf_r[_e3295_];
                                                                buf_r[_e3295_] = (_e4410_ + _e4409_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_7968_ = (_e4399_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_7968_ = u32();
                                                        }
                                                        let _e4415_ = phi_7968_;
                                                        phi_7967_ = _e4415_;
                                                        phi_11763_ = _e4355_;
                                                        if !(_e4400_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4418_ = phi_11763_;
                                                    if _e4418_ {
                                                        break;
                                                    }
                                                    let _e4419_ = buf_l[0];
                                                    let _e4420_ = bitcast<u32>(_e4419_);
                                                    let _e4421_ = (_e4420_ & 2139095040u);
                                                    if (_e4421_ == 2139095040u) {
                                                        phi_8028_ = true;
                                                    } else {
                                                        phi_8028_ = (_e4421_ == 0u);
                                                    }
                                                    let _e4425_ = phi_8028_;
                                                    let _e4428_ = buf_r[0];
                                                    let _e4429_ = bitcast<u32>(_e4428_);
                                                    let _e4430_ = (_e4429_ & 2139095040u);
                                                    if (_e4430_ == 2139095040u) {
                                                        phi_8046_ = true;
                                                    } else {
                                                        phi_8046_ = (_e4430_ == 0u);
                                                    }
                                                    let _e4434_ = phi_8046_;
                                                    workgroupBarrier();
                                                    let _e4439_ = bitcast<u32>(_e3279_[0].z);
                                                    let _e4440_ = (_e4439_ & 2139095040u);
                                                    if (_e4440_ == 2139095040u) {
                                                        phi_8065_ = true;
                                                    } else {
                                                        phi_8065_ = (_e4440_ == 0u);
                                                    }
                                                    let _e4444_ = phi_8065_;
                                                    let _e4447_ = bitcast<u32>(_e3279_[0].w);
                                                    let _e4448_ = (_e4447_ & 2139095040u);
                                                    if (_e4448_ == 2139095040u) {
                                                        phi_8081_ = true;
                                                    } else {
                                                        phi_8081_ = (_e4448_ == 0u);
                                                    }
                                                    let _e4452_ = phi_8081_;
                                                    if _e3312_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3295_] = bitcast<f32>(select(_e4439_, 0u, _e4444_));
                                                    if _e3312_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3295_] = bitcast<f32>(select(_e4447_, 0u, _e4452_));
                                                    workgroupBarrier();
                                                    phi_8100_ = 128u;
                                                    loop {
                                                        let _e4456_ = phi_8100_;
                                                        let _e4457_ = (_e4456_ > 0u);
                                                        if _e4457_ {
                                                            if (_e3295_ < _e4456_) {
                                                                let _e4459_ = (_e3295_ + _e4456_);
                                                                let _e4460_ = (_e4459_ < 320u);
                                                                if _e4460_ {
                                                                } else {
                                                                    phi_11777_ = true;
                                                                    break;
                                                                }
                                                                let _e4462_ = buf_l[_e4459_];
                                                                if _e3312_ {
                                                                } else {
                                                                    phi_11777_ = true;
                                                                    break;
                                                                }
                                                                let _e4463_ = buf_l[_e3295_];
                                                                buf_l[_e3295_] = (_e4463_ + _e4462_);
                                                                if _e4460_ {
                                                                } else {
                                                                    phi_11777_ = true;
                                                                    break;
                                                                }
                                                                let _e4466_ = buf_r[_e4459_];
                                                                if _e3312_ {
                                                                } else {
                                                                    phi_11777_ = true;
                                                                    break;
                                                                }
                                                                let _e4467_ = buf_r[_e3295_];
                                                                buf_r[_e3295_] = (_e4467_ + _e4466_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_8101_ = (_e4456_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_8101_ = u32();
                                                        }
                                                        let _e4472_ = phi_8101_;
                                                        phi_8100_ = _e4472_;
                                                        phi_11777_ = _e4418_;
                                                        if !(_e4457_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4475_ = phi_11777_;
                                                    if _e4475_ {
                                                        break;
                                                    }
                                                    let _e4476_ = buf_l[0];
                                                    let _e4477_ = bitcast<u32>(_e4476_);
                                                    let _e4478_ = (_e4477_ & 2139095040u);
                                                    if (_e4478_ == 2139095040u) {
                                                        phi_8161_ = true;
                                                    } else {
                                                        phi_8161_ = (_e4478_ == 0u);
                                                    }
                                                    let _e4482_ = phi_8161_;
                                                    let _e4485_ = buf_r[0];
                                                    let _e4486_ = bitcast<u32>(_e4485_);
                                                    let _e4487_ = (_e4486_ & 2139095040u);
                                                    if (_e4487_ == 2139095040u) {
                                                        phi_8179_ = true;
                                                    } else {
                                                        phi_8179_ = (_e4487_ == 0u);
                                                    }
                                                    let _e4491_ = phi_8179_;
                                                    workgroupBarrier();
                                                    if _e3413_ {
                                                        let _e4495_ = (_e4379_ < _e138_);
                                                        if _e4495_ {
                                                            if _e4495_ {
                                                            } else {
                                                                break;
                                                            }
                                                            weight_grads.member[_e4379_] = vec4<f32>(bitcast<f32>(select(_e4420_, 0u, _e4425_)), bitcast<f32>(select(_e4429_, 0u, _e4434_)), bitcast<f32>(select(_e4477_, 0u, _e4482_)), bitcast<f32>(select(_e4486_, 0u, _e4491_)));
                                                        }
                                                    }
                                                    let _e4499_ = (_e3291_ + 10u);
                                                    let _e4502_ = bitcast<u32>(_e3279_[1].x);
                                                    let _e4503_ = (_e4502_ & 2139095040u);
                                                    if (_e4503_ == 2139095040u) {
                                                        phi_8215_ = true;
                                                    } else {
                                                        phi_8215_ = (_e4503_ == 0u);
                                                    }
                                                    let _e4507_ = phi_8215_;
                                                    let _e4510_ = bitcast<u32>(_e3279_[1].y);
                                                    let _e4511_ = (_e4510_ & 2139095040u);
                                                    if (_e4511_ == 2139095040u) {
                                                        phi_8231_ = true;
                                                    } else {
                                                        phi_8231_ = (_e4511_ == 0u);
                                                    }
                                                    let _e4515_ = phi_8231_;
                                                    if _e3312_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3295_] = bitcast<f32>(select(_e4502_, 0u, _e4507_));
                                                    if _e3312_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3295_] = bitcast<f32>(select(_e4510_, 0u, _e4515_));
                                                    workgroupBarrier();
                                                    phi_8250_ = 128u;
                                                    loop {
                                                        let _e4519_ = phi_8250_;
                                                        let _e4520_ = (_e4519_ > 0u);
                                                        if _e4520_ {
                                                            if (_e3295_ < _e4519_) {
                                                                let _e4522_ = (_e3295_ + _e4519_);
                                                                let _e4523_ = (_e4522_ < 320u);
                                                                if _e4523_ {
                                                                } else {
                                                                    phi_11789_ = true;
                                                                    break;
                                                                }
                                                                let _e4525_ = buf_l[_e4522_];
                                                                if _e3312_ {
                                                                } else {
                                                                    phi_11789_ = true;
                                                                    break;
                                                                }
                                                                let _e4526_ = buf_l[_e3295_];
                                                                buf_l[_e3295_] = (_e4526_ + _e4525_);
                                                                if _e4523_ {
                                                                } else {
                                                                    phi_11789_ = true;
                                                                    break;
                                                                }
                                                                let _e4529_ = buf_r[_e4522_];
                                                                if _e3312_ {
                                                                } else {
                                                                    phi_11789_ = true;
                                                                    break;
                                                                }
                                                                let _e4530_ = buf_r[_e3295_];
                                                                buf_r[_e3295_] = (_e4530_ + _e4529_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_8251_ = (_e4519_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_8251_ = u32();
                                                        }
                                                        let _e4535_ = phi_8251_;
                                                        phi_8250_ = _e4535_;
                                                        phi_11789_ = _e4475_;
                                                        if !(_e4520_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4538_ = phi_11789_;
                                                    if _e4538_ {
                                                        break;
                                                    }
                                                    let _e4539_ = buf_l[0];
                                                    let _e4540_ = bitcast<u32>(_e4539_);
                                                    let _e4541_ = (_e4540_ & 2139095040u);
                                                    if (_e4541_ == 2139095040u) {
                                                        phi_8311_ = true;
                                                    } else {
                                                        phi_8311_ = (_e4541_ == 0u);
                                                    }
                                                    let _e4545_ = phi_8311_;
                                                    let _e4548_ = buf_r[0];
                                                    let _e4549_ = bitcast<u32>(_e4548_);
                                                    let _e4550_ = (_e4549_ & 2139095040u);
                                                    if (_e4550_ == 2139095040u) {
                                                        phi_8329_ = true;
                                                    } else {
                                                        phi_8329_ = (_e4550_ == 0u);
                                                    }
                                                    let _e4554_ = phi_8329_;
                                                    workgroupBarrier();
                                                    let _e4559_ = bitcast<u32>(_e3279_[1].z);
                                                    let _e4560_ = (_e4559_ & 2139095040u);
                                                    if (_e4560_ == 2139095040u) {
                                                        phi_8348_ = true;
                                                    } else {
                                                        phi_8348_ = (_e4560_ == 0u);
                                                    }
                                                    let _e4564_ = phi_8348_;
                                                    let _e4567_ = bitcast<u32>(_e3279_[1].w);
                                                    let _e4568_ = (_e4567_ & 2139095040u);
                                                    if (_e4568_ == 2139095040u) {
                                                        phi_8364_ = true;
                                                    } else {
                                                        phi_8364_ = (_e4568_ == 0u);
                                                    }
                                                    let _e4572_ = phi_8364_;
                                                    if _e3312_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3295_] = bitcast<f32>(select(_e4559_, 0u, _e4564_));
                                                    if _e3312_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3295_] = bitcast<f32>(select(_e4567_, 0u, _e4572_));
                                                    workgroupBarrier();
                                                    phi_8383_ = 128u;
                                                    loop {
                                                        let _e4576_ = phi_8383_;
                                                        let _e4577_ = (_e4576_ > 0u);
                                                        if _e4577_ {
                                                            if (_e3295_ < _e4576_) {
                                                                let _e4579_ = (_e3295_ + _e4576_);
                                                                let _e4580_ = (_e4579_ < 320u);
                                                                if _e4580_ {
                                                                } else {
                                                                    phi_11803_ = true;
                                                                    break;
                                                                }
                                                                let _e4582_ = buf_l[_e4579_];
                                                                if _e3312_ {
                                                                } else {
                                                                    phi_11803_ = true;
                                                                    break;
                                                                }
                                                                let _e4583_ = buf_l[_e3295_];
                                                                buf_l[_e3295_] = (_e4583_ + _e4582_);
                                                                if _e4580_ {
                                                                } else {
                                                                    phi_11803_ = true;
                                                                    break;
                                                                }
                                                                let _e4586_ = buf_r[_e4579_];
                                                                if _e3312_ {
                                                                } else {
                                                                    phi_11803_ = true;
                                                                    break;
                                                                }
                                                                let _e4587_ = buf_r[_e3295_];
                                                                buf_r[_e3295_] = (_e4587_ + _e4586_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_8384_ = (_e4576_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_8384_ = u32();
                                                        }
                                                        let _e4592_ = phi_8384_;
                                                        phi_8383_ = _e4592_;
                                                        phi_11803_ = _e4538_;
                                                        if !(_e4577_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4595_ = phi_11803_;
                                                    if _e4595_ {
                                                        break;
                                                    }
                                                    let _e4596_ = buf_l[0];
                                                    let _e4597_ = bitcast<u32>(_e4596_);
                                                    let _e4598_ = (_e4597_ & 2139095040u);
                                                    if (_e4598_ == 2139095040u) {
                                                        phi_8444_ = true;
                                                    } else {
                                                        phi_8444_ = (_e4598_ == 0u);
                                                    }
                                                    let _e4602_ = phi_8444_;
                                                    let _e4605_ = buf_r[0];
                                                    let _e4606_ = bitcast<u32>(_e4605_);
                                                    let _e4607_ = (_e4606_ & 2139095040u);
                                                    if (_e4607_ == 2139095040u) {
                                                        phi_8462_ = true;
                                                    } else {
                                                        phi_8462_ = (_e4607_ == 0u);
                                                    }
                                                    let _e4611_ = phi_8462_;
                                                    workgroupBarrier();
                                                    if _e3413_ {
                                                        let _e4615_ = (_e4499_ < _e138_);
                                                        if _e4615_ {
                                                            if _e4615_ {
                                                            } else {
                                                                break;
                                                            }
                                                            weight_grads.member[_e4499_] = vec4<f32>(bitcast<f32>(select(_e4540_, 0u, _e4545_)), bitcast<f32>(select(_e4549_, 0u, _e4554_)), bitcast<f32>(select(_e4597_, 0u, _e4602_)), bitcast<f32>(select(_e4606_, 0u, _e4611_)));
                                                        }
                                                    }
                                                    let _e4619_ = (_e3291_ + 11u);
                                                    let _e4622_ = bitcast<u32>(_e3279_[2].x);
                                                    let _e4623_ = (_e4622_ & 2139095040u);
                                                    if (_e4623_ == 2139095040u) {
                                                        phi_8498_ = true;
                                                    } else {
                                                        phi_8498_ = (_e4623_ == 0u);
                                                    }
                                                    let _e4627_ = phi_8498_;
                                                    let _e4630_ = bitcast<u32>(_e3279_[2].y);
                                                    let _e4631_ = (_e4630_ & 2139095040u);
                                                    if (_e4631_ == 2139095040u) {
                                                        phi_8514_ = true;
                                                    } else {
                                                        phi_8514_ = (_e4631_ == 0u);
                                                    }
                                                    let _e4635_ = phi_8514_;
                                                    if _e3312_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3295_] = bitcast<f32>(select(_e4622_, 0u, _e4627_));
                                                    if _e3312_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3295_] = bitcast<f32>(select(_e4630_, 0u, _e4635_));
                                                    workgroupBarrier();
                                                    phi_8533_ = 128u;
                                                    loop {
                                                        let _e4639_ = phi_8533_;
                                                        let _e4640_ = (_e4639_ > 0u);
                                                        if _e4640_ {
                                                            if (_e3295_ < _e4639_) {
                                                                let _e4642_ = (_e3295_ + _e4639_);
                                                                let _e4643_ = (_e4642_ < 320u);
                                                                if _e4643_ {
                                                                } else {
                                                                    phi_11815_ = true;
                                                                    break;
                                                                }
                                                                let _e4645_ = buf_l[_e4642_];
                                                                if _e3312_ {
                                                                } else {
                                                                    phi_11815_ = true;
                                                                    break;
                                                                }
                                                                let _e4646_ = buf_l[_e3295_];
                                                                buf_l[_e3295_] = (_e4646_ + _e4645_);
                                                                if _e4643_ {
                                                                } else {
                                                                    phi_11815_ = true;
                                                                    break;
                                                                }
                                                                let _e4649_ = buf_r[_e4642_];
                                                                if _e3312_ {
                                                                } else {
                                                                    phi_11815_ = true;
                                                                    break;
                                                                }
                                                                let _e4650_ = buf_r[_e3295_];
                                                                buf_r[_e3295_] = (_e4650_ + _e4649_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_8534_ = (_e4639_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_8534_ = u32();
                                                        }
                                                        let _e4655_ = phi_8534_;
                                                        phi_8533_ = _e4655_;
                                                        phi_11815_ = _e4595_;
                                                        if !(_e4640_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4658_ = phi_11815_;
                                                    if _e4658_ {
                                                        break;
                                                    }
                                                    let _e4659_ = buf_l[0];
                                                    let _e4660_ = bitcast<u32>(_e4659_);
                                                    let _e4661_ = (_e4660_ & 2139095040u);
                                                    if (_e4661_ == 2139095040u) {
                                                        phi_8594_ = true;
                                                    } else {
                                                        phi_8594_ = (_e4661_ == 0u);
                                                    }
                                                    let _e4665_ = phi_8594_;
                                                    let _e4668_ = buf_r[0];
                                                    let _e4669_ = bitcast<u32>(_e4668_);
                                                    let _e4670_ = (_e4669_ & 2139095040u);
                                                    if (_e4670_ == 2139095040u) {
                                                        phi_8612_ = true;
                                                    } else {
                                                        phi_8612_ = (_e4670_ == 0u);
                                                    }
                                                    let _e4674_ = phi_8612_;
                                                    workgroupBarrier();
                                                    let _e4679_ = bitcast<u32>(_e3279_[2].z);
                                                    let _e4680_ = (_e4679_ & 2139095040u);
                                                    if (_e4680_ == 2139095040u) {
                                                        phi_8631_ = true;
                                                    } else {
                                                        phi_8631_ = (_e4680_ == 0u);
                                                    }
                                                    let _e4684_ = phi_8631_;
                                                    let _e4687_ = bitcast<u32>(_e3279_[2].w);
                                                    let _e4688_ = (_e4687_ & 2139095040u);
                                                    if (_e4688_ == 2139095040u) {
                                                        phi_8647_ = true;
                                                    } else {
                                                        phi_8647_ = (_e4688_ == 0u);
                                                    }
                                                    let _e4692_ = phi_8647_;
                                                    if _e3312_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_l[_e3295_] = bitcast<f32>(select(_e4679_, 0u, _e4684_));
                                                    if _e3312_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e3295_] = bitcast<f32>(select(_e4687_, 0u, _e4692_));
                                                    workgroupBarrier();
                                                    phi_8666_ = 128u;
                                                    loop {
                                                        let _e4696_ = phi_8666_;
                                                        let _e4697_ = (_e4696_ > 0u);
                                                        if _e4697_ {
                                                            if (_e3295_ < _e4696_) {
                                                                let _e4699_ = (_e3295_ + _e4696_);
                                                                let _e4700_ = (_e4699_ < 320u);
                                                                if _e4700_ {
                                                                } else {
                                                                    phi_11829_ = true;
                                                                    break;
                                                                }
                                                                let _e4702_ = buf_l[_e4699_];
                                                                if _e3312_ {
                                                                } else {
                                                                    phi_11829_ = true;
                                                                    break;
                                                                }
                                                                let _e4703_ = buf_l[_e3295_];
                                                                buf_l[_e3295_] = (_e4703_ + _e4702_);
                                                                if _e4700_ {
                                                                } else {
                                                                    phi_11829_ = true;
                                                                    break;
                                                                }
                                                                let _e4706_ = buf_r[_e4699_];
                                                                if _e3312_ {
                                                                } else {
                                                                    phi_11829_ = true;
                                                                    break;
                                                                }
                                                                let _e4707_ = buf_r[_e3295_];
                                                                buf_r[_e3295_] = (_e4707_ + _e4706_);
                                                            }
                                                            workgroupBarrier();
                                                            phi_8667_ = (_e4696_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_8667_ = u32();
                                                        }
                                                        let _e4712_ = phi_8667_;
                                                        phi_8666_ = _e4712_;
                                                        phi_11829_ = _e4658_;
                                                        if !(_e4697_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e4715_ = phi_11829_;
                                                    if _e4715_ {
                                                        break;
                                                    }
                                                    let _e4716_ = buf_l[0];
                                                    let _e4717_ = bitcast<u32>(_e4716_);
                                                    let _e4718_ = (_e4717_ & 2139095040u);
                                                    if (_e4718_ == 2139095040u) {
                                                        phi_8727_ = true;
                                                    } else {
                                                        phi_8727_ = (_e4718_ == 0u);
                                                    }
                                                    let _e4722_ = phi_8727_;
                                                    let _e4725_ = buf_r[0];
                                                    let _e4726_ = bitcast<u32>(_e4725_);
                                                    let _e4727_ = (_e4726_ & 2139095040u);
                                                    if (_e4727_ == 2139095040u) {
                                                        phi_8745_ = true;
                                                    } else {
                                                        phi_8745_ = (_e4727_ == 0u);
                                                    }
                                                    let _e4731_ = phi_8745_;
                                                    workgroupBarrier();
                                                    if _e3413_ {
                                                        let _e4735_ = (_e4619_ < _e138_);
                                                        if _e4735_ {
                                                            if _e4735_ {
                                                            } else {
                                                                break;
                                                            }
                                                            weight_grads.member[_e4619_] = vec4<f32>(bitcast<f32>(select(_e4660_, 0u, _e4665_)), bitcast<f32>(select(_e4669_, 0u, _e4674_)), bitcast<f32>(select(_e4717_, 0u, _e4722_)), bitcast<f32>(select(_e4726_, 0u, _e4731_)));
                                                        }
                                                    }
                                                    phi_11849_ = _e4715_;
                                                }
                                                let _e4739_ = phi_11849_;
                                                let _e4740_ = bitcast<u32>(_e3277_);
                                                let _e4741_ = (_e4740_ & 2139095040u);
                                                if (_e4741_ == 2139095040u) {
                                                    phi_8777_ = true;
                                                } else {
                                                    phi_8777_ = (_e4741_ == 0u);
                                                }
                                                let _e4745_ = phi_8777_;
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e3295_] = bitcast<f32>(select(_e4740_, 0u, _e4745_));
                                                if _e3312_ {
                                                } else {
                                                    break;
                                                }
                                                buf_r[_e3295_] = 0f;
                                                workgroupBarrier();
                                                phi_8812_ = 128u;
                                                loop {
                                                    let _e4749_ = phi_8812_;
                                                    let _e4750_ = (_e4749_ > 0u);
                                                    if _e4750_ {
                                                        if (_e3295_ < _e4749_) {
                                                            let _e4752_ = (_e3295_ + _e4749_);
                                                            let _e4753_ = (_e4752_ < 320u);
                                                            if _e4753_ {
                                                            } else {
                                                                phi_11841_ = true;
                                                                break;
                                                            }
                                                            let _e4755_ = buf_l[_e4752_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11841_ = true;
                                                                break;
                                                            }
                                                            let _e4756_ = buf_l[_e3295_];
                                                            buf_l[_e3295_] = (_e4756_ + _e4755_);
                                                            if _e4753_ {
                                                            } else {
                                                                phi_11841_ = true;
                                                                break;
                                                            }
                                                            let _e4759_ = buf_r[_e4752_];
                                                            if _e3312_ {
                                                            } else {
                                                                phi_11841_ = true;
                                                                break;
                                                            }
                                                            let _e4760_ = buf_r[_e3295_];
                                                            buf_r[_e3295_] = (_e4760_ + _e4759_);
                                                        }
                                                        workgroupBarrier();
                                                        phi_8813_ = (_e4749_ >> bitcast<u32>(1i));
                                                    } else {
                                                        phi_8813_ = u32();
                                                    }
                                                    let _e4765_ = phi_8813_;
                                                    phi_8812_ = _e4765_;
                                                    phi_11841_ = _e4739_;
                                                    if !(_e4750_) {
                                                        break;
                                                    }
                                                }
                                                let _e4768_ = phi_11841_;
                                                if _e4768_ {
                                                    break;
                                                }
                                                let _e4769_ = buf_l[0];
                                                let _e4770_ = bitcast<u32>(_e4769_);
                                                let _e4771_ = (_e4770_ & 2139095040u);
                                                if (_e4771_ == 2139095040u) {
                                                    phi_8873_ = true;
                                                } else {
                                                    phi_8873_ = (_e4771_ == 0u);
                                                }
                                                let _e4775_ = phi_8873_;
                                                workgroupBarrier();
                                                if _e3413_ {
                                                    let _e4778_ = (_e3291_ + 12u);
                                                    let _e4780_ = (_e4778_ < _e138_);
                                                    if _e4780_ {
                                                        if _e4780_ {
                                                        } else {
                                                            break;
                                                        }
                                                        weight_grads.member[_e4778_] = vec4<f32>(bitcast<f32>(select(_e4770_, 0u, _e4775_)), 0f, 0f, 0f);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    if (_e159_ != 1u) {
                                    } else {
                                        let _e4786_ = uniforms.member.member_6_;
                                        let _e4788_ = ((_e4786_ & 1u) != 0u);
                                        let _e4791_ = uniforms.member.member_5_;
                                        let _e4792_ = (_e4791_ == 3u);
                                        let _e4793_ = select(1u, 2u, _e4792_);
                                        let _e4794_ = (_e4791_ != 0u);
                                        let _e4797_ = (_e123_.x * 256u);
                                        if (_e123_.z >= _e152_) {
                                        } else {
                                            if (_e4797_ >= _e143_) {
                                            } else {
                                                let _e4800_ = (_e4797_ + _e140_);
                                                if (_e4800_ >= _e143_) {
                                                    phi_11203_ = false;
                                                    phi_9587_ = type_20_(0f, 0f);
                                                } else {
                                                    let _e4802_ = select(6u, 3u, _e4788_);
                                                    phi_8947_ = 0u;
                                                    phi_8950_ = 0f;
                                                    phi_8952_ = 0f;
                                                    loop {
                                                        let _e4804_ = phi_8947_;
                                                        let _e4806_ = phi_8950_;
                                                        let _e4808_ = phi_8952_;
                                                        local_56_ = _e4808_;
                                                        local_57_ = _e4806_;
                                                        let _e4809_ = (_e4804_ < _e149_);
                                                        if _e4809_ {
                                                            let _e4811_ = ((_e123_.z * _e149_) + _e4804_);
                                                            let _e4812_ = (_e4811_ * 16u);
                                                            let _e4813_ = (_e4812_ + 12u);
                                                            let _e4814_ = (_e4813_ < _e130_);
                                                            if _e4814_ {
                                                                if _e4814_ {
                                                                } else {
                                                                    phi_11140_ = true;
                                                                    break;
                                                                }
                                                                let _e4817_ = readout_params.member[_e4813_];
                                                                phi_8975_ = _e4817_;
                                                            } else {
                                                                phi_8975_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4819_ = phi_8975_;
                                                            let _e4821_ = bitcast<u32>(_e4819_.x);
                                                            let _e4822_ = (_e4821_ & 2139095040u);
                                                            if (_e4822_ == 2139095040u) {
                                                                phi_8987_ = true;
                                                            } else {
                                                                phi_8987_ = (_e4822_ == 0u);
                                                            }
                                                            let _e4826_ = phi_8987_;
                                                            let _e4828_ = bitcast<f32>(select(_e4821_, 0u, _e4826_));
                                                            let _e4829_ = (_e4811_ * _e143_);
                                                            let _e4831_ = ((_e4829_ + _e4800_) * _e4802_);
                                                            let _e4832_ = (_e4831_ < _e128_);
                                                            if _e4832_ {
                                                                if _e4832_ {
                                                                } else {
                                                                    phi_11140_ = true;
                                                                    break;
                                                                }
                                                                let _e4835_ = l4_taps.member[_e4831_];
                                                                phi_9007_ = _e4835_;
                                                            } else {
                                                                phi_9007_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4837_ = phi_9007_;
                                                            let _e4838_ = (_e4831_ + 1u);
                                                            let _e4839_ = (_e4838_ < _e128_);
                                                            if _e4839_ {
                                                                if _e4839_ {
                                                                } else {
                                                                    phi_11140_ = true;
                                                                    break;
                                                                }
                                                                let _e4842_ = l4_taps.member[_e4838_];
                                                                phi_9020_ = _e4842_;
                                                            } else {
                                                                phi_9020_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4844_ = phi_9020_;
                                                            let _e4845_ = (_e4831_ + 2u);
                                                            let _e4846_ = (_e4845_ < _e128_);
                                                            if _e4846_ {
                                                                if _e4846_ {
                                                                } else {
                                                                    phi_11140_ = true;
                                                                    break;
                                                                }
                                                                let _e4849_ = l4_taps.member[_e4845_];
                                                                phi_9033_ = _e4849_;
                                                            } else {
                                                                phi_9033_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4851_ = phi_9033_;
                                                            let _e4852_ = (_e4812_ + 3u);
                                                            let _e4853_ = (_e4852_ < _e130_);
                                                            if _e4853_ {
                                                                if _e4853_ {
                                                                } else {
                                                                    phi_11140_ = true;
                                                                    break;
                                                                }
                                                                let _e4856_ = readout_params.member[_e4852_];
                                                                phi_9046_ = _e4856_;
                                                            } else {
                                                                phi_9046_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4858_ = phi_9046_;
                                                            let _e4859_ = (_e4812_ + 4u);
                                                            let _e4860_ = (_e4859_ < _e130_);
                                                            if _e4860_ {
                                                                if _e4860_ {
                                                                } else {
                                                                    phi_11140_ = true;
                                                                    break;
                                                                }
                                                                let _e4863_ = readout_params.member[_e4859_];
                                                                phi_9059_ = _e4863_;
                                                            } else {
                                                                phi_9059_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4865_ = phi_9059_;
                                                            let _e4866_ = (_e4812_ + 5u);
                                                            let _e4867_ = (_e4866_ < _e130_);
                                                            if _e4867_ {
                                                                if _e4867_ {
                                                                } else {
                                                                    phi_11140_ = true;
                                                                    break;
                                                                }
                                                                let _e4870_ = readout_params.member[_e4866_];
                                                                phi_9072_ = _e4870_;
                                                            } else {
                                                                phi_9072_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                            }
                                                            let _e4872_ = phi_9072_;
                                                            let _e4920_ = (_e4800_ >= _e4793_);
                                                            if _e4920_ {
                                                                let _e4923_ = ((_e4829_ + (_e4800_ - _e4793_)) * _e4802_);
                                                                let _e4924_ = (_e4923_ < _e126_);
                                                                if _e4924_ {
                                                                    if _e4924_ {
                                                                    } else {
                                                                        phi_11140_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4927_ = l2_taps.member[_e4923_];
                                                                    phi_9139_ = _e4927_;
                                                                } else {
                                                                    phi_9139_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e4929_ = phi_9139_;
                                                                let _e4930_ = (_e4923_ + 1u);
                                                                let _e4931_ = (_e4930_ < _e126_);
                                                                if _e4931_ {
                                                                    if _e4931_ {
                                                                    } else {
                                                                        phi_11140_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4934_ = l2_taps.member[_e4930_];
                                                                    phi_9152_ = _e4934_;
                                                                } else {
                                                                    phi_9152_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e4936_ = phi_9152_;
                                                                let _e4937_ = (_e4923_ + 2u);
                                                                let _e4938_ = (_e4937_ < _e126_);
                                                                if _e4938_ {
                                                                    if _e4938_ {
                                                                    } else {
                                                                        phi_11140_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4941_ = l2_taps.member[_e4937_];
                                                                    phi_9165_ = _e4941_;
                                                                } else {
                                                                    phi_9165_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e4943_ = phi_9165_;
                                                                let _e4944_ = (_e4812_ < _e130_);
                                                                if _e4944_ {
                                                                    if _e4944_ {
                                                                    } else {
                                                                        phi_11140_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4947_ = readout_params.member[_e4812_];
                                                                    phi_9177_ = _e4947_;
                                                                } else {
                                                                    phi_9177_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e4949_ = phi_9177_;
                                                                let _e4950_ = (_e4812_ + 1u);
                                                                let _e4951_ = (_e4950_ < _e130_);
                                                                if _e4951_ {
                                                                    if _e4951_ {
                                                                    } else {
                                                                        phi_11140_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4954_ = readout_params.member[_e4950_];
                                                                    phi_9190_ = _e4954_;
                                                                } else {
                                                                    phi_9190_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e4956_ = phi_9190_;
                                                                let _e4957_ = (_e4812_ + 2u);
                                                                let _e4958_ = (_e4957_ < _e130_);
                                                                if _e4958_ {
                                                                    if _e4958_ {
                                                                    } else {
                                                                        phi_11140_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4961_ = readout_params.member[_e4957_];
                                                                    phi_9203_ = _e4961_;
                                                                } else {
                                                                    phi_9203_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e4963_ = phi_9203_;
                                                                phi_9251_ = (((((_e4929_.x * _e4949_.x) + (_e4936_.x * _e4956_.x)) + (_e4943_.x * _e4963_.x)) + (((_e4929_.y * _e4949_.y) + (_e4936_.y * _e4956_.y)) + (_e4943_.y * _e4963_.y))) + ((((_e4929_.z * _e4949_.z) + (_e4936_.z * _e4956_.z)) + (_e4943_.z * _e4963_.z)) + (((_e4929_.w * _e4949_.w) + (_e4936_.w * _e4956_.w)) + (_e4943_.w * _e4963_.w))));
                                                            } else {
                                                                phi_9251_ = 0f;
                                                            }
                                                            let _e5012_ = phi_9251_;
                                                            let _e5015_ = bitcast<u32>((_e4828_ * (_e5012_ + (((((_e4837_.x * _e4858_.x) + (_e4844_.x * _e4865_.x)) + (_e4851_.x * _e4872_.x)) + (((_e4837_.y * _e4858_.y) + (_e4844_.y * _e4865_.y)) + (_e4851_.y * _e4872_.y))) + ((((_e4837_.z * _e4858_.z) + (_e4844_.z * _e4865_.z)) + (_e4851_.z * _e4872_.z)) + (((_e4837_.w * _e4858_.w) + (_e4844_.w * _e4865_.w)) + (_e4851_.w * _e4872_.w)))))));
                                                            let _e5016_ = (_e5015_ & 2139095040u);
                                                            if (_e5016_ == 2139095040u) {
                                                                phi_9264_ = true;
                                                            } else {
                                                                phi_9264_ = (_e5016_ == 0u);
                                                            }
                                                            let _e5020_ = phi_9264_;
                                                            if _e4788_ {
                                                                phi_9552_ = _e4806_;
                                                            } else {
                                                                let _e5024_ = (_e4831_ + 3u);
                                                                let _e5025_ = (_e5024_ < _e128_);
                                                                if _e5025_ {
                                                                    if _e5025_ {
                                                                    } else {
                                                                        phi_11140_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5028_ = l4_taps.member[_e5024_];
                                                                    phi_9286_ = _e5028_;
                                                                } else {
                                                                    phi_9286_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5030_ = phi_9286_;
                                                                let _e5031_ = (_e4831_ + 4u);
                                                                let _e5032_ = (_e5031_ < _e128_);
                                                                if _e5032_ {
                                                                    if _e5032_ {
                                                                    } else {
                                                                        phi_11140_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5035_ = l4_taps.member[_e5031_];
                                                                    phi_9299_ = _e5035_;
                                                                } else {
                                                                    phi_9299_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5037_ = phi_9299_;
                                                                let _e5038_ = (_e4831_ + 5u);
                                                                let _e5039_ = (_e5038_ < _e128_);
                                                                if _e5039_ {
                                                                    if _e5039_ {
                                                                    } else {
                                                                        phi_11140_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5042_ = l4_taps.member[_e5038_];
                                                                    phi_9312_ = _e5042_;
                                                                } else {
                                                                    phi_9312_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5044_ = phi_9312_;
                                                                let _e5045_ = (_e4812_ + 9u);
                                                                let _e5046_ = (_e5045_ < _e130_);
                                                                if _e5046_ {
                                                                    if _e5046_ {
                                                                    } else {
                                                                        phi_11140_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5049_ = readout_params.member[_e5045_];
                                                                    phi_9325_ = _e5049_;
                                                                } else {
                                                                    phi_9325_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5051_ = phi_9325_;
                                                                let _e5052_ = (_e4812_ + 10u);
                                                                let _e5053_ = (_e5052_ < _e130_);
                                                                if _e5053_ {
                                                                    if _e5053_ {
                                                                    } else {
                                                                        phi_11140_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5056_ = readout_params.member[_e5052_];
                                                                    phi_9338_ = _e5056_;
                                                                } else {
                                                                    phi_9338_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5058_ = phi_9338_;
                                                                let _e5059_ = (_e4812_ + 11u);
                                                                let _e5060_ = (_e5059_ < _e130_);
                                                                if _e5060_ {
                                                                    if _e5060_ {
                                                                    } else {
                                                                        phi_11140_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5063_ = readout_params.member[_e5059_];
                                                                    phi_9351_ = _e5063_;
                                                                } else {
                                                                    phi_9351_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                }
                                                                let _e5065_ = phi_9351_;
                                                                if _e4920_ {
                                                                    let _e5115_ = ((_e4829_ + (_e4800_ - _e4793_)) * _e4802_);
                                                                    let _e5116_ = (_e5115_ + 3u);
                                                                    let _e5117_ = (_e5116_ < _e126_);
                                                                    if _e5117_ {
                                                                        if _e5117_ {
                                                                        } else {
                                                                            phi_11140_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5120_ = l2_taps.member[_e5116_];
                                                                        phi_9419_ = _e5120_;
                                                                    } else {
                                                                        phi_9419_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e5122_ = phi_9419_;
                                                                    let _e5123_ = (_e5115_ + 4u);
                                                                    let _e5124_ = (_e5123_ < _e126_);
                                                                    if _e5124_ {
                                                                        if _e5124_ {
                                                                        } else {
                                                                            phi_11140_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5127_ = l2_taps.member[_e5123_];
                                                                        phi_9432_ = _e5127_;
                                                                    } else {
                                                                        phi_9432_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e5129_ = phi_9432_;
                                                                    let _e5130_ = (_e5115_ + 5u);
                                                                    let _e5131_ = (_e5130_ < _e126_);
                                                                    if _e5131_ {
                                                                        if _e5131_ {
                                                                        } else {
                                                                            phi_11140_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5134_ = l2_taps.member[_e5130_];
                                                                        phi_9445_ = _e5134_;
                                                                    } else {
                                                                        phi_9445_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e5136_ = phi_9445_;
                                                                    let _e5137_ = (_e4812_ + 6u);
                                                                    let _e5138_ = (_e5137_ < _e130_);
                                                                    if _e5138_ {
                                                                        if _e5138_ {
                                                                        } else {
                                                                            phi_11140_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5141_ = readout_params.member[_e5137_];
                                                                        phi_9458_ = _e5141_;
                                                                    } else {
                                                                        phi_9458_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e5143_ = phi_9458_;
                                                                    let _e5144_ = (_e4812_ + 7u);
                                                                    let _e5145_ = (_e5144_ < _e130_);
                                                                    if _e5145_ {
                                                                        if _e5145_ {
                                                                        } else {
                                                                            phi_11140_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5148_ = readout_params.member[_e5144_];
                                                                        phi_9471_ = _e5148_;
                                                                    } else {
                                                                        phi_9471_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e5150_ = phi_9471_;
                                                                    let _e5151_ = (_e4812_ + 8u);
                                                                    let _e5152_ = (_e5151_ < _e130_);
                                                                    if _e5152_ {
                                                                        if _e5152_ {
                                                                        } else {
                                                                            phi_11140_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5155_ = readout_params.member[_e5151_];
                                                                        phi_9484_ = _e5155_;
                                                                    } else {
                                                                        phi_9484_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                    }
                                                                    let _e5157_ = phi_9484_;
                                                                    phi_9532_ = (((((_e5122_.x * _e5143_.x) + (_e5129_.x * _e5150_.x)) + (_e5136_.x * _e5157_.x)) + (((_e5122_.y * _e5143_.y) + (_e5129_.y * _e5150_.y)) + (_e5136_.y * _e5157_.y))) + ((((_e5122_.z * _e5143_.z) + (_e5129_.z * _e5150_.z)) + (_e5136_.z * _e5157_.z)) + (((_e5122_.w * _e5143_.w) + (_e5129_.w * _e5150_.w)) + (_e5136_.w * _e5157_.w))));
                                                                } else {
                                                                    phi_9532_ = 0f;
                                                                }
                                                                let _e5206_ = phi_9532_;
                                                                let _e5209_ = bitcast<u32>((_e4828_ * (_e5206_ + (((((_e5030_.x * _e5051_.x) + (_e5037_.x * _e5058_.x)) + (_e5044_.x * _e5065_.x)) + (((_e5030_.y * _e5051_.y) + (_e5037_.y * _e5058_.y)) + (_e5044_.y * _e5065_.y))) + ((((_e5030_.z * _e5051_.z) + (_e5037_.z * _e5058_.z)) + (_e5044_.z * _e5065_.z)) + (((_e5030_.w * _e5051_.w) + (_e5037_.w * _e5058_.w)) + (_e5044_.w * _e5065_.w)))))));
                                                                let _e5210_ = (_e5209_ & 2139095040u);
                                                                if (_e5210_ == 2139095040u) {
                                                                    phi_9545_ = true;
                                                                } else {
                                                                    phi_9545_ = (_e5210_ == 0u);
                                                                }
                                                                let _e5214_ = phi_9545_;
                                                                phi_9552_ = (_e4806_ + bitcast<f32>(select(_e5209_, 0u, _e5214_)));
                                                            }
                                                            let _e5219_ = phi_9552_;
                                                            phi_8948_ = (_e4804_ + 1u);
                                                            phi_8951_ = _e5219_;
                                                            phi_8953_ = (_e4808_ + bitcast<f32>(select(_e5015_, 0u, _e5020_)));
                                                        } else {
                                                            phi_8948_ = u32();
                                                            phi_8951_ = f32();
                                                            phi_8953_ = f32();
                                                        }
                                                        let _e5222_ = phi_8948_;
                                                        let _e5224_ = phi_8951_;
                                                        let _e5226_ = phi_8953_;
                                                        phi_8947_ = _e5222_;
                                                        phi_8950_ = _e5224_;
                                                        phi_8952_ = _e5226_;
                                                        phi_11140_ = false;
                                                        if !(_e4809_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e5229_ = phi_11140_;
                                                    if _e5229_ {
                                                        break;
                                                    }
                                                    let _e5231_ = local_56_;
                                                    let _e5232_ = bitcast<u32>(_e5231_);
                                                    let _e5233_ = (_e5232_ & 2139095040u);
                                                    if (_e5233_ == 2139095040u) {
                                                        phi_9564_ = true;
                                                    } else {
                                                        phi_9564_ = (_e5233_ == 0u);
                                                    }
                                                    let _e5237_ = phi_9564_;
                                                    let _e5241_ = local_57_;
                                                    let _e5242_ = bitcast<u32>(_e5241_);
                                                    let _e5243_ = (_e5242_ & 2139095040u);
                                                    if (_e5243_ == 2139095040u) {
                                                        phi_9580_ = true;
                                                    } else {
                                                        phi_9580_ = (_e5243_ == 0u);
                                                    }
                                                    let _e5247_ = phi_9580_;
                                                    phi_11203_ = _e5229_;
                                                    phi_9587_ = type_20_(bitcast<f32>(select(_e5232_, 0u, _e5237_)), bitcast<f32>(select(_e5242_, 0u, _e5247_)));
                                                }
                                                let _e5252_ = phi_11203_;
                                                let _e5254_ = phi_9587_;
                                                let _e5257_ = (64u + _e140_);
                                                let _e5258_ = (_e5257_ < 320u);
                                                if _e5258_ {
                                                } else {
                                                    break;
                                                }
                                                buf_l[_e5257_] = _e5254_.member;
                                                if _e4788_ {
                                                } else {
                                                    if _e5258_ {
                                                    } else {
                                                        break;
                                                    }
                                                    buf_r[_e5257_] = _e5254_.member_1_;
                                                }
                                                if _e4794_ {
                                                    if (_e140_ < 64u) {
                                                        if (_e4800_ >= 64u) {
                                                            let _e5263_ = (_e4800_ - 64u);
                                                            if (_e5263_ >= _e143_) {
                                                                phi_11230_ = _e5252_;
                                                                phi_10271_ = type_20_(0f, 0f);
                                                            } else {
                                                                let _e5265_ = select(6u, 3u, _e4788_);
                                                                phi_9631_ = 0u;
                                                                phi_9634_ = 0f;
                                                                phi_9636_ = 0f;
                                                                loop {
                                                                    let _e5267_ = phi_9631_;
                                                                    let _e5269_ = phi_9634_;
                                                                    let _e5271_ = phi_9636_;
                                                                    local_58_ = _e5271_;
                                                                    local_59_ = _e5269_;
                                                                    let _e5272_ = (_e5267_ < _e149_);
                                                                    if _e5272_ {
                                                                        let _e5274_ = ((_e123_.z * _e149_) + _e5267_);
                                                                        let _e5275_ = (_e5274_ * 16u);
                                                                        let _e5276_ = (_e5275_ + 12u);
                                                                        let _e5277_ = (_e5276_ < _e130_);
                                                                        if _e5277_ {
                                                                            if _e5277_ {
                                                                            } else {
                                                                                phi_11179_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5280_ = readout_params.member[_e5276_];
                                                                            phi_9659_ = _e5280_;
                                                                        } else {
                                                                            phi_9659_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5282_ = phi_9659_;
                                                                        let _e5284_ = bitcast<u32>(_e5282_.x);
                                                                        let _e5285_ = (_e5284_ & 2139095040u);
                                                                        if (_e5285_ == 2139095040u) {
                                                                            phi_9671_ = true;
                                                                        } else {
                                                                            phi_9671_ = (_e5285_ == 0u);
                                                                        }
                                                                        let _e5289_ = phi_9671_;
                                                                        let _e5291_ = bitcast<f32>(select(_e5284_, 0u, _e5289_));
                                                                        let _e5292_ = (_e5274_ * _e143_);
                                                                        let _e5294_ = ((_e5292_ + _e5263_) * _e5265_);
                                                                        let _e5295_ = (_e5294_ < _e128_);
                                                                        if _e5295_ {
                                                                            if _e5295_ {
                                                                            } else {
                                                                                phi_11179_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5298_ = l4_taps.member[_e5294_];
                                                                            phi_9691_ = _e5298_;
                                                                        } else {
                                                                            phi_9691_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5300_ = phi_9691_;
                                                                        let _e5301_ = (_e5294_ + 1u);
                                                                        let _e5302_ = (_e5301_ < _e128_);
                                                                        if _e5302_ {
                                                                            if _e5302_ {
                                                                            } else {
                                                                                phi_11179_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5305_ = l4_taps.member[_e5301_];
                                                                            phi_9704_ = _e5305_;
                                                                        } else {
                                                                            phi_9704_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5307_ = phi_9704_;
                                                                        let _e5308_ = (_e5294_ + 2u);
                                                                        let _e5309_ = (_e5308_ < _e128_);
                                                                        if _e5309_ {
                                                                            if _e5309_ {
                                                                            } else {
                                                                                phi_11179_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5312_ = l4_taps.member[_e5308_];
                                                                            phi_9717_ = _e5312_;
                                                                        } else {
                                                                            phi_9717_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5314_ = phi_9717_;
                                                                        let _e5315_ = (_e5275_ + 3u);
                                                                        let _e5316_ = (_e5315_ < _e130_);
                                                                        if _e5316_ {
                                                                            if _e5316_ {
                                                                            } else {
                                                                                phi_11179_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5319_ = readout_params.member[_e5315_];
                                                                            phi_9730_ = _e5319_;
                                                                        } else {
                                                                            phi_9730_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5321_ = phi_9730_;
                                                                        let _e5322_ = (_e5275_ + 4u);
                                                                        let _e5323_ = (_e5322_ < _e130_);
                                                                        if _e5323_ {
                                                                            if _e5323_ {
                                                                            } else {
                                                                                phi_11179_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5326_ = readout_params.member[_e5322_];
                                                                            phi_9743_ = _e5326_;
                                                                        } else {
                                                                            phi_9743_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5328_ = phi_9743_;
                                                                        let _e5329_ = (_e5275_ + 5u);
                                                                        let _e5330_ = (_e5329_ < _e130_);
                                                                        if _e5330_ {
                                                                            if _e5330_ {
                                                                            } else {
                                                                                phi_11179_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5333_ = readout_params.member[_e5329_];
                                                                            phi_9756_ = _e5333_;
                                                                        } else {
                                                                            phi_9756_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                        }
                                                                        let _e5335_ = phi_9756_;
                                                                        let _e5383_ = (_e5263_ >= _e4793_);
                                                                        if _e5383_ {
                                                                            let _e5386_ = ((_e5292_ + (_e5263_ - _e4793_)) * _e5265_);
                                                                            let _e5387_ = (_e5386_ < _e126_);
                                                                            if _e5387_ {
                                                                                if _e5387_ {
                                                                                } else {
                                                                                    phi_11179_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5390_ = l2_taps.member[_e5386_];
                                                                                phi_9823_ = _e5390_;
                                                                            } else {
                                                                                phi_9823_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5392_ = phi_9823_;
                                                                            let _e5393_ = (_e5386_ + 1u);
                                                                            let _e5394_ = (_e5393_ < _e126_);
                                                                            if _e5394_ {
                                                                                if _e5394_ {
                                                                                } else {
                                                                                    phi_11179_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5397_ = l2_taps.member[_e5393_];
                                                                                phi_9836_ = _e5397_;
                                                                            } else {
                                                                                phi_9836_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5399_ = phi_9836_;
                                                                            let _e5400_ = (_e5386_ + 2u);
                                                                            let _e5401_ = (_e5400_ < _e126_);
                                                                            if _e5401_ {
                                                                                if _e5401_ {
                                                                                } else {
                                                                                    phi_11179_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5404_ = l2_taps.member[_e5400_];
                                                                                phi_9849_ = _e5404_;
                                                                            } else {
                                                                                phi_9849_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5406_ = phi_9849_;
                                                                            let _e5407_ = (_e5275_ < _e130_);
                                                                            if _e5407_ {
                                                                                if _e5407_ {
                                                                                } else {
                                                                                    phi_11179_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5410_ = readout_params.member[_e5275_];
                                                                                phi_9861_ = _e5410_;
                                                                            } else {
                                                                                phi_9861_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5412_ = phi_9861_;
                                                                            let _e5413_ = (_e5275_ + 1u);
                                                                            let _e5414_ = (_e5413_ < _e130_);
                                                                            if _e5414_ {
                                                                                if _e5414_ {
                                                                                } else {
                                                                                    phi_11179_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5417_ = readout_params.member[_e5413_];
                                                                                phi_9874_ = _e5417_;
                                                                            } else {
                                                                                phi_9874_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5419_ = phi_9874_;
                                                                            let _e5420_ = (_e5275_ + 2u);
                                                                            let _e5421_ = (_e5420_ < _e130_);
                                                                            if _e5421_ {
                                                                                if _e5421_ {
                                                                                } else {
                                                                                    phi_11179_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5424_ = readout_params.member[_e5420_];
                                                                                phi_9887_ = _e5424_;
                                                                            } else {
                                                                                phi_9887_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5426_ = phi_9887_;
                                                                            phi_9935_ = (((((_e5392_.x * _e5412_.x) + (_e5399_.x * _e5419_.x)) + (_e5406_.x * _e5426_.x)) + (((_e5392_.y * _e5412_.y) + (_e5399_.y * _e5419_.y)) + (_e5406_.y * _e5426_.y))) + ((((_e5392_.z * _e5412_.z) + (_e5399_.z * _e5419_.z)) + (_e5406_.z * _e5426_.z)) + (((_e5392_.w * _e5412_.w) + (_e5399_.w * _e5419_.w)) + (_e5406_.w * _e5426_.w))));
                                                                        } else {
                                                                            phi_9935_ = 0f;
                                                                        }
                                                                        let _e5475_ = phi_9935_;
                                                                        let _e5478_ = bitcast<u32>((_e5291_ * (_e5475_ + (((((_e5300_.x * _e5321_.x) + (_e5307_.x * _e5328_.x)) + (_e5314_.x * _e5335_.x)) + (((_e5300_.y * _e5321_.y) + (_e5307_.y * _e5328_.y)) + (_e5314_.y * _e5335_.y))) + ((((_e5300_.z * _e5321_.z) + (_e5307_.z * _e5328_.z)) + (_e5314_.z * _e5335_.z)) + (((_e5300_.w * _e5321_.w) + (_e5307_.w * _e5328_.w)) + (_e5314_.w * _e5335_.w)))))));
                                                                        let _e5479_ = (_e5478_ & 2139095040u);
                                                                        if (_e5479_ == 2139095040u) {
                                                                            phi_9948_ = true;
                                                                        } else {
                                                                            phi_9948_ = (_e5479_ == 0u);
                                                                        }
                                                                        let _e5483_ = phi_9948_;
                                                                        if _e4788_ {
                                                                            phi_10236_ = _e5269_;
                                                                        } else {
                                                                            let _e5487_ = (_e5294_ + 3u);
                                                                            let _e5488_ = (_e5487_ < _e128_);
                                                                            if _e5488_ {
                                                                                if _e5488_ {
                                                                                } else {
                                                                                    phi_11179_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5491_ = l4_taps.member[_e5487_];
                                                                                phi_9970_ = _e5491_;
                                                                            } else {
                                                                                phi_9970_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5493_ = phi_9970_;
                                                                            let _e5494_ = (_e5294_ + 4u);
                                                                            let _e5495_ = (_e5494_ < _e128_);
                                                                            if _e5495_ {
                                                                                if _e5495_ {
                                                                                } else {
                                                                                    phi_11179_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5498_ = l4_taps.member[_e5494_];
                                                                                phi_9983_ = _e5498_;
                                                                            } else {
                                                                                phi_9983_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5500_ = phi_9983_;
                                                                            let _e5501_ = (_e5294_ + 5u);
                                                                            let _e5502_ = (_e5501_ < _e128_);
                                                                            if _e5502_ {
                                                                                if _e5502_ {
                                                                                } else {
                                                                                    phi_11179_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5505_ = l4_taps.member[_e5501_];
                                                                                phi_9996_ = _e5505_;
                                                                            } else {
                                                                                phi_9996_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5507_ = phi_9996_;
                                                                            let _e5508_ = (_e5275_ + 9u);
                                                                            let _e5509_ = (_e5508_ < _e130_);
                                                                            if _e5509_ {
                                                                                if _e5509_ {
                                                                                } else {
                                                                                    phi_11179_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5512_ = readout_params.member[_e5508_];
                                                                                phi_10009_ = _e5512_;
                                                                            } else {
                                                                                phi_10009_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5514_ = phi_10009_;
                                                                            let _e5515_ = (_e5275_ + 10u);
                                                                            let _e5516_ = (_e5515_ < _e130_);
                                                                            if _e5516_ {
                                                                                if _e5516_ {
                                                                                } else {
                                                                                    phi_11179_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5519_ = readout_params.member[_e5515_];
                                                                                phi_10022_ = _e5519_;
                                                                            } else {
                                                                                phi_10022_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5521_ = phi_10022_;
                                                                            let _e5522_ = (_e5275_ + 11u);
                                                                            let _e5523_ = (_e5522_ < _e130_);
                                                                            if _e5523_ {
                                                                                if _e5523_ {
                                                                                } else {
                                                                                    phi_11179_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5526_ = readout_params.member[_e5522_];
                                                                                phi_10035_ = _e5526_;
                                                                            } else {
                                                                                phi_10035_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                            }
                                                                            let _e5528_ = phi_10035_;
                                                                            if _e5383_ {
                                                                                let _e5578_ = ((_e5292_ + (_e5263_ - _e4793_)) * _e5265_);
                                                                                let _e5579_ = (_e5578_ + 3u);
                                                                                let _e5580_ = (_e5579_ < _e126_);
                                                                                if _e5580_ {
                                                                                    if _e5580_ {
                                                                                    } else {
                                                                                        phi_11179_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5583_ = l2_taps.member[_e5579_];
                                                                                    phi_10103_ = _e5583_;
                                                                                } else {
                                                                                    phi_10103_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e5585_ = phi_10103_;
                                                                                let _e5586_ = (_e5578_ + 4u);
                                                                                let _e5587_ = (_e5586_ < _e126_);
                                                                                if _e5587_ {
                                                                                    if _e5587_ {
                                                                                    } else {
                                                                                        phi_11179_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5590_ = l2_taps.member[_e5586_];
                                                                                    phi_10116_ = _e5590_;
                                                                                } else {
                                                                                    phi_10116_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e5592_ = phi_10116_;
                                                                                let _e5593_ = (_e5578_ + 5u);
                                                                                let _e5594_ = (_e5593_ < _e126_);
                                                                                if _e5594_ {
                                                                                    if _e5594_ {
                                                                                    } else {
                                                                                        phi_11179_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5597_ = l2_taps.member[_e5593_];
                                                                                    phi_10129_ = _e5597_;
                                                                                } else {
                                                                                    phi_10129_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e5599_ = phi_10129_;
                                                                                let _e5600_ = (_e5275_ + 6u);
                                                                                let _e5601_ = (_e5600_ < _e130_);
                                                                                if _e5601_ {
                                                                                    if _e5601_ {
                                                                                    } else {
                                                                                        phi_11179_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5604_ = readout_params.member[_e5600_];
                                                                                    phi_10142_ = _e5604_;
                                                                                } else {
                                                                                    phi_10142_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e5606_ = phi_10142_;
                                                                                let _e5607_ = (_e5275_ + 7u);
                                                                                let _e5608_ = (_e5607_ < _e130_);
                                                                                if _e5608_ {
                                                                                    if _e5608_ {
                                                                                    } else {
                                                                                        phi_11179_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5611_ = readout_params.member[_e5607_];
                                                                                    phi_10155_ = _e5611_;
                                                                                } else {
                                                                                    phi_10155_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e5613_ = phi_10155_;
                                                                                let _e5614_ = (_e5275_ + 8u);
                                                                                let _e5615_ = (_e5614_ < _e130_);
                                                                                if _e5615_ {
                                                                                    if _e5615_ {
                                                                                    } else {
                                                                                        phi_11179_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5618_ = readout_params.member[_e5614_];
                                                                                    phi_10168_ = _e5618_;
                                                                                } else {
                                                                                    phi_10168_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                                                }
                                                                                let _e5620_ = phi_10168_;
                                                                                phi_10216_ = (((((_e5585_.x * _e5606_.x) + (_e5592_.x * _e5613_.x)) + (_e5599_.x * _e5620_.x)) + (((_e5585_.y * _e5606_.y) + (_e5592_.y * _e5613_.y)) + (_e5599_.y * _e5620_.y))) + ((((_e5585_.z * _e5606_.z) + (_e5592_.z * _e5613_.z)) + (_e5599_.z * _e5620_.z)) + (((_e5585_.w * _e5606_.w) + (_e5592_.w * _e5613_.w)) + (_e5599_.w * _e5620_.w))));
                                                                            } else {
                                                                                phi_10216_ = 0f;
                                                                            }
                                                                            let _e5669_ = phi_10216_;
                                                                            let _e5672_ = bitcast<u32>((_e5291_ * (_e5669_ + (((((_e5493_.x * _e5514_.x) + (_e5500_.x * _e5521_.x)) + (_e5507_.x * _e5528_.x)) + (((_e5493_.y * _e5514_.y) + (_e5500_.y * _e5521_.y)) + (_e5507_.y * _e5528_.y))) + ((((_e5493_.z * _e5514_.z) + (_e5500_.z * _e5521_.z)) + (_e5507_.z * _e5528_.z)) + (((_e5493_.w * _e5514_.w) + (_e5500_.w * _e5521_.w)) + (_e5507_.w * _e5528_.w)))))));
                                                                            let _e5673_ = (_e5672_ & 2139095040u);
                                                                            if (_e5673_ == 2139095040u) {
                                                                                phi_10229_ = true;
                                                                            } else {
                                                                                phi_10229_ = (_e5673_ == 0u);
                                                                            }
                                                                            let _e5677_ = phi_10229_;
                                                                            phi_10236_ = (_e5269_ + bitcast<f32>(select(_e5672_, 0u, _e5677_)));
                                                                        }
                                                                        let _e5682_ = phi_10236_;
                                                                        phi_9632_ = (_e5267_ + 1u);
                                                                        phi_9635_ = _e5682_;
                                                                        phi_9637_ = (_e5271_ + bitcast<f32>(select(_e5478_, 0u, _e5483_)));
                                                                    } else {
                                                                        phi_9632_ = u32();
                                                                        phi_9635_ = f32();
                                                                        phi_9637_ = f32();
                                                                    }
                                                                    let _e5685_ = phi_9632_;
                                                                    let _e5687_ = phi_9635_;
                                                                    let _e5689_ = phi_9637_;
                                                                    phi_9631_ = _e5685_;
                                                                    phi_9634_ = _e5687_;
                                                                    phi_9636_ = _e5689_;
                                                                    phi_11179_ = _e5252_;
                                                                    if !(_e5272_) {
                                                                        break;
                                                                    }
                                                                }
                                                                let _e5692_ = phi_11179_;
                                                                if _e5692_ {
                                                                    break;
                                                                }
                                                                let _e5694_ = local_58_;
                                                                let _e5695_ = bitcast<u32>(_e5694_);
                                                                let _e5696_ = (_e5695_ & 2139095040u);
                                                                if (_e5696_ == 2139095040u) {
                                                                    phi_10248_ = true;
                                                                } else {
                                                                    phi_10248_ = (_e5696_ == 0u);
                                                                }
                                                                let _e5700_ = phi_10248_;
                                                                let _e5704_ = local_59_;
                                                                let _e5705_ = bitcast<u32>(_e5704_);
                                                                let _e5706_ = (_e5705_ & 2139095040u);
                                                                if (_e5706_ == 2139095040u) {
                                                                    phi_10264_ = true;
                                                                } else {
                                                                    phi_10264_ = (_e5706_ == 0u);
                                                                }
                                                                let _e5710_ = phi_10264_;
                                                                phi_11230_ = _e5692_;
                                                                phi_10271_ = type_20_(bitcast<f32>(select(_e5695_, 0u, _e5700_)), bitcast<f32>(select(_e5705_, 0u, _e5710_)));
                                                            }
                                                            let _e5715_ = phi_11230_;
                                                            let _e5717_ = phi_10271_;
                                                            phi_11229_ = _e5715_;
                                                            phi_10276_ = _e5717_;
                                                        } else {
                                                            phi_11229_ = _e5252_;
                                                            phi_10276_ = type_20_(0f, 0f);
                                                        }
                                                        let _e5719_ = phi_11229_;
                                                        let _e5721_ = phi_10276_;
                                                        let _e5724_ = (_e140_ < 320u);
                                                        if _e5724_ {
                                                        } else {
                                                            break;
                                                        }
                                                        buf_l[_e140_] = _e5721_.member;
                                                        if _e4788_ {
                                                        } else {
                                                            if _e5724_ {
                                                            } else {
                                                                break;
                                                            }
                                                            buf_r[_e140_] = _e5721_.member_1_;
                                                        }
                                                        phi_11227_ = _e5719_;
                                                    } else {
                                                        phi_11227_ = _e5252_;
                                                    }
                                                    let _e5728_ = phi_11227_;
                                                    phi_11226_ = _e5728_;
                                                } else {
                                                    phi_11226_ = _e5252_;
                                                }
                                                let _e5730_ = phi_11226_;
                                                workgroupBarrier();
                                                if _e4794_ {
                                                    if (_e140_ < 128u) {
                                                        let _e5734_ = ((_e4797_ >> bitcast<u32>(1i)) + _e140_);
                                                        if (_e5734_ < _e146_) {
                                                            let _e5737_ = (_e140_ << bitcast<u32>(1i));
                                                            let _e5738_ = (64u + _e5737_);
                                                            let _e5739_ = (_e4791_ == 1u);
                                                            if _e5739_ {
                                                                local_3_ = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                let _e5740_ = (_e5737_ + 49u);
                                                                if (_e5740_ < 320u) {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e5743_ = buf_l[_e5740_];
                                                                let _e5746_ = local_3_[0];
                                                                if (_e5738_ < 320u) {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e5749_ = buf_l[_e5738_];
                                                                let _e5750_ = (_e5737_ + 34u);
                                                                if (_e5750_ < 320u) {
                                                                } else {
                                                                    break;
                                                                }
                                                                let _e5753_ = buf_l[_e5750_];
                                                                phi_10343_ = 1u;
                                                                phi_10346_ = ((0.5f * _e5743_) + (_e5746_ * (_e5749_ + _e5753_)));
                                                                loop {
                                                                    let _e5758_ = phi_10343_;
                                                                    let _e5760_ = phi_10346_;
                                                                    local_60_ = _e5760_;
                                                                    let _e5761_ = (_e5758_ < 8u);
                                                                    if _e5761_ {
                                                                        if _e5761_ {
                                                                        } else {
                                                                            phi_11238_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5763_ = local_3_[_e5758_];
                                                                        let _e5764_ = (2u * _e5758_);
                                                                        let _e5765_ = (_e5738_ - _e5764_);
                                                                        if (_e5765_ < 320u) {
                                                                        } else {
                                                                            phi_11238_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5768_ = buf_l[_e5765_];
                                                                        let _e5770_ = (_e5738_ - (30u - _e5764_));
                                                                        if (_e5770_ < 320u) {
                                                                        } else {
                                                                            phi_11238_ = true;
                                                                            break;
                                                                        }
                                                                        let _e5773_ = buf_l[_e5770_];
                                                                        phi_10344_ = (_e5758_ + 1u);
                                                                        phi_10347_ = (_e5760_ + (_e5763_ * (_e5768_ + _e5773_)));
                                                                    } else {
                                                                        phi_10344_ = u32();
                                                                        phi_10347_ = f32();
                                                                    }
                                                                    let _e5779_ = phi_10344_;
                                                                    let _e5781_ = phi_10347_;
                                                                    phi_10343_ = _e5779_;
                                                                    phi_10346_ = _e5781_;
                                                                    phi_11238_ = _e5730_;
                                                                    if !(_e5761_) {
                                                                        break;
                                                                    }
                                                                }
                                                                let _e5784_ = phi_11238_;
                                                                if _e5784_ {
                                                                    break;
                                                                }
                                                                let _e5786_ = local_60_;
                                                                let _e5787_ = bitcast<u32>(_e5786_);
                                                                let _e5788_ = (_e5787_ & 2139095040u);
                                                                if (_e5788_ == 2139095040u) {
                                                                    phi_10394_ = true;
                                                                } else {
                                                                    phi_10394_ = (_e5788_ == 0u);
                                                                }
                                                                let _e5792_ = phi_10394_;
                                                                phi_11244_ = _e5784_;
                                                                phi_10607_ = bitcast<f32>(select(_e5787_, 0u, _e5792_));
                                                            } else {
                                                                if (_e4791_ == 2u) {
                                                                    local_4_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                    let _e5796_ = (_e5737_ + 33u);
                                                                    if (_e5796_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e5799_ = buf_l[_e5796_];
                                                                    let _e5802_ = local_4_[0];
                                                                    if (_e5738_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e5805_ = buf_l[_e5738_];
                                                                    let _e5806_ = (_e5737_ + 2u);
                                                                    if (_e5806_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e5809_ = buf_l[_e5806_];
                                                                    phi_10434_ = 1u;
                                                                    phi_10437_ = ((0.5f * _e5799_) + (_e5802_ * (_e5805_ + _e5809_)));
                                                                    loop {
                                                                        let _e5814_ = phi_10434_;
                                                                        let _e5816_ = phi_10437_;
                                                                        local_61_ = _e5816_;
                                                                        let _e5817_ = (_e5814_ < 16u);
                                                                        if _e5817_ {
                                                                            if _e5817_ {
                                                                            } else {
                                                                                phi_11235_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5819_ = local_4_[_e5814_];
                                                                            let _e5820_ = (2u * _e5814_);
                                                                            let _e5821_ = (_e5738_ - _e5820_);
                                                                            if (_e5821_ < 320u) {
                                                                            } else {
                                                                                phi_11235_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5824_ = buf_l[_e5821_];
                                                                            let _e5826_ = (_e5738_ - (62u - _e5820_));
                                                                            if (_e5826_ < 320u) {
                                                                            } else {
                                                                                phi_11235_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5829_ = buf_l[_e5826_];
                                                                            phi_10435_ = (_e5814_ + 1u);
                                                                            phi_10438_ = (_e5816_ + (_e5819_ * (_e5824_ + _e5829_)));
                                                                        } else {
                                                                            phi_10435_ = u32();
                                                                            phi_10438_ = f32();
                                                                        }
                                                                        let _e5835_ = phi_10435_;
                                                                        let _e5837_ = phi_10438_;
                                                                        phi_10434_ = _e5835_;
                                                                        phi_10437_ = _e5837_;
                                                                        phi_11235_ = _e5730_;
                                                                        if !(_e5817_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e5840_ = phi_11235_;
                                                                    if _e5840_ {
                                                                        break;
                                                                    }
                                                                    let _e5842_ = local_61_;
                                                                    let _e5843_ = bitcast<u32>(_e5842_);
                                                                    let _e5844_ = (_e5843_ & 2139095040u);
                                                                    if (_e5844_ == 2139095040u) {
                                                                        phi_10485_ = true;
                                                                    } else {
                                                                        phi_10485_ = (_e5844_ == 0u);
                                                                    }
                                                                    let _e5848_ = phi_10485_;
                                                                    phi_11247_ = _e5840_;
                                                                    phi_10606_ = bitcast<f32>(select(_e5843_, 0u, _e5848_));
                                                                } else {
                                                                    if _e4792_ {
                                                                        local_5_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                        let _e5851_ = (_e5737_ + 53u);
                                                                        if (_e5851_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e5854_ = buf_l[_e5851_];
                                                                        let _e5857_ = local_5_[0];
                                                                        if (_e5738_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e5860_ = buf_l[_e5738_];
                                                                        let _e5861_ = (_e5737_ + 42u);
                                                                        if (_e5861_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e5864_ = buf_l[_e5861_];
                                                                        phi_10525_ = 1u;
                                                                        phi_10528_ = ((0.5f * _e5854_) + (_e5857_ * (_e5860_ + _e5864_)));
                                                                        loop {
                                                                            let _e5869_ = phi_10525_;
                                                                            let _e5871_ = phi_10528_;
                                                                            local_62_ = _e5871_;
                                                                            let _e5872_ = (_e5869_ < 6u);
                                                                            if _e5872_ {
                                                                                if _e5872_ {
                                                                                } else {
                                                                                    phi_11223_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5874_ = local_5_[_e5869_];
                                                                                let _e5875_ = (2u * _e5869_);
                                                                                let _e5876_ = (_e5738_ - _e5875_);
                                                                                if (_e5876_ < 320u) {
                                                                                } else {
                                                                                    phi_11223_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5879_ = buf_l[_e5876_];
                                                                                let _e5881_ = (_e5738_ - (22u - _e5875_));
                                                                                if (_e5881_ < 320u) {
                                                                                } else {
                                                                                    phi_11223_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e5884_ = buf_l[_e5881_];
                                                                                phi_10526_ = (_e5869_ + 1u);
                                                                                phi_10529_ = (_e5871_ + (_e5874_ * (_e5879_ + _e5884_)));
                                                                            } else {
                                                                                phi_10526_ = u32();
                                                                                phi_10529_ = f32();
                                                                            }
                                                                            let _e5890_ = phi_10526_;
                                                                            let _e5892_ = phi_10529_;
                                                                            phi_10525_ = _e5890_;
                                                                            phi_10528_ = _e5892_;
                                                                            phi_11223_ = _e5730_;
                                                                            if !(_e5872_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e5895_ = phi_11223_;
                                                                        if _e5895_ {
                                                                            break;
                                                                        }
                                                                        let _e5897_ = local_62_;
                                                                        let _e5898_ = bitcast<u32>(_e5897_);
                                                                        let _e5899_ = (_e5898_ & 2139095040u);
                                                                        if (_e5899_ == 2139095040u) {
                                                                            phi_10576_ = true;
                                                                        } else {
                                                                            phi_10576_ = (_e5899_ == 0u);
                                                                        }
                                                                        let _e5903_ = phi_10576_;
                                                                        phi_11250_ = _e5895_;
                                                                        phi_10605_ = bitcast<f32>(select(_e5898_, 0u, _e5903_));
                                                                    } else {
                                                                        if (_e5738_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e5908_ = buf_l[_e5738_];
                                                                        let _e5909_ = bitcast<u32>(_e5908_);
                                                                        let _e5910_ = (_e5909_ & 2139095040u);
                                                                        if (_e5910_ == 2139095040u) {
                                                                            phi_10599_ = true;
                                                                        } else {
                                                                            phi_10599_ = (_e5910_ == 0u);
                                                                        }
                                                                        let _e5914_ = phi_10599_;
                                                                        phi_11250_ = _e5730_;
                                                                        phi_10605_ = bitcast<f32>(select(_e5909_, 0u, _e5914_));
                                                                    }
                                                                    let _e5918_ = phi_11250_;
                                                                    let _e5920_ = phi_10605_;
                                                                    phi_11247_ = _e5918_;
                                                                    phi_10606_ = _e5920_;
                                                                }
                                                                let _e5922_ = phi_11247_;
                                                                let _e5924_ = phi_10606_;
                                                                phi_11244_ = _e5922_;
                                                                phi_10607_ = _e5924_;
                                                            }
                                                            let _e5926_ = phi_11244_;
                                                            let _e5928_ = phi_10607_;
                                                            if _e4788_ {
                                                                let _e5930_ = ((_e123_.z * _e146_) + _e5734_);
                                                                let _e5931_ = (_e5930_ < _e134_);
                                                                if _e5931_ {
                                                                    if _e5931_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e5930_] = _e5928_;
                                                                }
                                                            } else {
                                                                if _e5739_ {
                                                                    local = array<f32, 8>(-0.0037190318f, 0.0067807497f, -0.011574901f, 0.020059772f, -0.0321522f, 0.053894565f, -0.09967082f, 0.31638187f);
                                                                    let _e5934_ = (_e5737_ + 49u);
                                                                    if (_e5934_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e5937_ = buf_r[_e5934_];
                                                                    let _e5940_ = local[0];
                                                                    if (_e5738_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e5943_ = buf_r[_e5738_];
                                                                    let _e5944_ = (_e5737_ + 34u);
                                                                    if (_e5944_ < 320u) {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    let _e5947_ = buf_r[_e5944_];
                                                                    phi_10657_ = 1u;
                                                                    phi_10660_ = ((0.5f * _e5937_) + (_e5940_ * (_e5943_ + _e5947_)));
                                                                    loop {
                                                                        let _e5952_ = phi_10657_;
                                                                        let _e5954_ = phi_10660_;
                                                                        local_63_ = _e5954_;
                                                                        let _e5955_ = (_e5952_ < 8u);
                                                                        if _e5955_ {
                                                                            if _e5955_ {
                                                                            } else {
                                                                                phi_11258_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5957_ = local[_e5952_];
                                                                            let _e5958_ = (2u * _e5952_);
                                                                            let _e5959_ = (_e5738_ - _e5958_);
                                                                            if (_e5959_ < 320u) {
                                                                            } else {
                                                                                phi_11258_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5962_ = buf_r[_e5959_];
                                                                            let _e5964_ = (_e5738_ - (30u - _e5958_));
                                                                            if (_e5964_ < 320u) {
                                                                            } else {
                                                                                phi_11258_ = true;
                                                                                break;
                                                                            }
                                                                            let _e5967_ = buf_r[_e5964_];
                                                                            phi_10658_ = (_e5952_ + 1u);
                                                                            phi_10661_ = (_e5954_ + (_e5957_ * (_e5962_ + _e5967_)));
                                                                        } else {
                                                                            phi_10658_ = u32();
                                                                            phi_10661_ = f32();
                                                                        }
                                                                        let _e5973_ = phi_10658_;
                                                                        let _e5975_ = phi_10661_;
                                                                        phi_10657_ = _e5973_;
                                                                        phi_10660_ = _e5975_;
                                                                        phi_11258_ = _e5926_;
                                                                        if !(_e5955_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e5978_ = phi_11258_;
                                                                    if _e5978_ {
                                                                        break;
                                                                    }
                                                                    let _e5980_ = local_63_;
                                                                    let _e5981_ = bitcast<u32>(_e5980_);
                                                                    let _e5982_ = (_e5981_ & 2139095040u);
                                                                    if (_e5982_ == 2139095040u) {
                                                                        phi_10708_ = true;
                                                                    } else {
                                                                        phi_10708_ = (_e5982_ == 0u);
                                                                    }
                                                                    let _e5986_ = phi_10708_;
                                                                    phi_10921_ = bitcast<f32>(select(_e5981_, 0u, _e5986_));
                                                                } else {
                                                                    if (_e4791_ == 2u) {
                                                                        local_1_ = array<f32, 16>(-0.0000030161927f, 0.000025978801f, -0.00009532145f, 0.00025873948f, -0.0005904824f, 0.0011974211f, -0.0022247788f, 0.0038630106f, -0.006360153f, 0.010050423f, -0.015425002f, 0.02331519f, -0.035414346f, 0.056081638f, -0.10138782f, 0.31670853f);
                                                                        let _e5990_ = (_e5737_ + 33u);
                                                                        if (_e5990_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e5993_ = buf_r[_e5990_];
                                                                        let _e5996_ = local_1_[0];
                                                                        if (_e5738_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e5999_ = buf_r[_e5738_];
                                                                        let _e6000_ = (_e5737_ + 2u);
                                                                        if (_e6000_ < 320u) {
                                                                        } else {
                                                                            break;
                                                                        }
                                                                        let _e6003_ = buf_r[_e6000_];
                                                                        phi_10748_ = 1u;
                                                                        phi_10751_ = ((0.5f * _e5993_) + (_e5996_ * (_e5999_ + _e6003_)));
                                                                        loop {
                                                                            let _e6008_ = phi_10748_;
                                                                            let _e6010_ = phi_10751_;
                                                                            local_64_ = _e6010_;
                                                                            let _e6011_ = (_e6008_ < 16u);
                                                                            if _e6011_ {
                                                                                if _e6011_ {
                                                                                } else {
                                                                                    phi_11255_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e6013_ = local_1_[_e6008_];
                                                                                let _e6014_ = (2u * _e6008_);
                                                                                let _e6015_ = (_e5738_ - _e6014_);
                                                                                if (_e6015_ < 320u) {
                                                                                } else {
                                                                                    phi_11255_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e6018_ = buf_r[_e6015_];
                                                                                let _e6020_ = (_e5738_ - (62u - _e6014_));
                                                                                if (_e6020_ < 320u) {
                                                                                } else {
                                                                                    phi_11255_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e6023_ = buf_r[_e6020_];
                                                                                phi_10749_ = (_e6008_ + 1u);
                                                                                phi_10752_ = (_e6010_ + (_e6013_ * (_e6018_ + _e6023_)));
                                                                            } else {
                                                                                phi_10749_ = u32();
                                                                                phi_10752_ = f32();
                                                                            }
                                                                            let _e6029_ = phi_10749_;
                                                                            let _e6031_ = phi_10752_;
                                                                            phi_10748_ = _e6029_;
                                                                            phi_10751_ = _e6031_;
                                                                            phi_11255_ = _e5926_;
                                                                            if !(_e6011_) {
                                                                                break;
                                                                            }
                                                                        }
                                                                        let _e6034_ = phi_11255_;
                                                                        if _e6034_ {
                                                                            break;
                                                                        }
                                                                        let _e6036_ = local_64_;
                                                                        let _e6037_ = bitcast<u32>(_e6036_);
                                                                        let _e6038_ = (_e6037_ & 2139095040u);
                                                                        if (_e6038_ == 2139095040u) {
                                                                            phi_10799_ = true;
                                                                        } else {
                                                                            phi_10799_ = (_e6038_ == 0u);
                                                                        }
                                                                        let _e6042_ = phi_10799_;
                                                                        phi_10920_ = bitcast<f32>(select(_e6037_, 0u, _e6042_));
                                                                    } else {
                                                                        if _e4792_ {
                                                                            local_2_ = array<f32, 6>(-0.00033715367f, 0.0024783495f, -0.010084119f, 0.03044847f, -0.08188581f, 0.30938026f);
                                                                            let _e6045_ = (_e5737_ + 53u);
                                                                            if (_e6045_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e6048_ = buf_r[_e6045_];
                                                                            let _e6051_ = local_2_[0];
                                                                            if (_e5738_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e6054_ = buf_r[_e5738_];
                                                                            let _e6055_ = (_e5737_ + 42u);
                                                                            if (_e6055_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e6058_ = buf_r[_e6055_];
                                                                            phi_10839_ = 1u;
                                                                            phi_10842_ = ((0.5f * _e6048_) + (_e6051_ * (_e6054_ + _e6058_)));
                                                                            loop {
                                                                                let _e6063_ = phi_10839_;
                                                                                let _e6065_ = phi_10842_;
                                                                                local_65_ = _e6065_;
                                                                                let _e6066_ = (_e6063_ < 6u);
                                                                                if _e6066_ {
                                                                                    if _e6066_ {
                                                                                    } else {
                                                                                        phi_11241_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e6068_ = local_2_[_e6063_];
                                                                                    let _e6069_ = (2u * _e6063_);
                                                                                    let _e6070_ = (_e5738_ - _e6069_);
                                                                                    if (_e6070_ < 320u) {
                                                                                    } else {
                                                                                        phi_11241_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e6073_ = buf_r[_e6070_];
                                                                                    let _e6075_ = (_e5738_ - (22u - _e6069_));
                                                                                    if (_e6075_ < 320u) {
                                                                                    } else {
                                                                                        phi_11241_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e6078_ = buf_r[_e6075_];
                                                                                    phi_10840_ = (_e6063_ + 1u);
                                                                                    phi_10843_ = (_e6065_ + (_e6068_ * (_e6073_ + _e6078_)));
                                                                                } else {
                                                                                    phi_10840_ = u32();
                                                                                    phi_10843_ = f32();
                                                                                }
                                                                                let _e6084_ = phi_10840_;
                                                                                let _e6086_ = phi_10843_;
                                                                                phi_10839_ = _e6084_;
                                                                                phi_10842_ = _e6086_;
                                                                                phi_11241_ = _e5926_;
                                                                                if !(_e6066_) {
                                                                                    break;
                                                                                }
                                                                            }
                                                                            let _e6089_ = phi_11241_;
                                                                            if _e6089_ {
                                                                                break;
                                                                            }
                                                                            let _e6091_ = local_65_;
                                                                            let _e6092_ = bitcast<u32>(_e6091_);
                                                                            let _e6093_ = (_e6092_ & 2139095040u);
                                                                            if (_e6093_ == 2139095040u) {
                                                                                phi_10890_ = true;
                                                                            } else {
                                                                                phi_10890_ = (_e6093_ == 0u);
                                                                            }
                                                                            let _e6097_ = phi_10890_;
                                                                            phi_10919_ = bitcast<f32>(select(_e6092_, 0u, _e6097_));
                                                                        } else {
                                                                            if (_e5738_ < 320u) {
                                                                            } else {
                                                                                break;
                                                                            }
                                                                            let _e6102_ = buf_r[_e5738_];
                                                                            let _e6103_ = bitcast<u32>(_e6102_);
                                                                            let _e6104_ = (_e6103_ & 2139095040u);
                                                                            if (_e6104_ == 2139095040u) {
                                                                                phi_10913_ = true;
                                                                            } else {
                                                                                phi_10913_ = (_e6104_ == 0u);
                                                                            }
                                                                            let _e6108_ = phi_10913_;
                                                                            phi_10919_ = bitcast<f32>(select(_e6103_, 0u, _e6108_));
                                                                        }
                                                                        let _e6112_ = phi_10919_;
                                                                        phi_10920_ = _e6112_;
                                                                    }
                                                                    let _e6114_ = phi_10920_;
                                                                    phi_10921_ = _e6114_;
                                                                }
                                                                let _e6116_ = phi_10921_;
                                                                let _e6119_ = (((_e123_.z * _e146_) + _e5734_) * 2u);
                                                                let _e6120_ = (_e6119_ < _e134_);
                                                                if _e6120_ {
                                                                    if _e6120_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e6119_] = _e5928_;
                                                                }
                                                                let _e6123_ = (_e6119_ + 1u);
                                                                let _e6124_ = (_e6123_ < _e134_);
                                                                if _e6124_ {
                                                                    if _e6124_ {
                                                                    } else {
                                                                        break;
                                                                    }
                                                                    primary_out.member[_e6123_] = _e6116_;
                                                                }
                                                            }
                                                        }
                                                    }
                                                } else {
                                                    if (_e4800_ < _e146_) {
                                                        if _e5258_ {
                                                        } else {
                                                            break;
                                                        }
                                                        let _e6128_ = buf_l[_e5257_];
                                                        if _e4788_ {
                                                            let _e6130_ = ((_e123_.z * _e146_) + _e4800_);
                                                            let _e6131_ = (_e6130_ < _e134_);
                                                            if _e6131_ {
                                                                if _e6131_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                primary_out.member[_e6130_] = _e6128_;
                                                            }
                                                        } else {
                                                            if _e5258_ {
                                                            } else {
                                                                break;
                                                            }
                                                            let _e6135_ = buf_r[_e5257_];
                                                            let _e6138_ = (((_e123_.z * _e146_) + _e4800_) * 2u);
                                                            let _e6139_ = (_e6138_ < _e134_);
                                                            if _e6139_ {
                                                                if _e6139_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                primary_out.member[_e6138_] = _e6128_;
                                                            }
                                                            let _e6142_ = (_e6138_ + 1u);
                                                            let _e6143_ = (_e6142_ < _e134_);
                                                            if _e6143_ {
                                                                if _e6143_ {
                                                                } else {
                                                                    break;
                                                                }
                                                                primary_out.member[_e6142_] = _e6135_;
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
