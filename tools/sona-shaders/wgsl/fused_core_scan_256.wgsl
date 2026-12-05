struct type_7_ {
    member: array<vec4<f32>>,
}

struct type_15_ {
    member: u32,
    member_1_: u32,
}

struct type_17_ {
    member: u32,
    member_1_: u32,
    member_2_: u32,
    member_3_: u32,
    member_4_: u32,
    member_5_: f32,
    member_6_: f32,
    member_7_: u32,
}

struct type_18_ {
    member: type_17_,
}

struct type_29_ {
    member: f32,
    member_1_: f32,
}

struct type_30_ {
    member: f32,
    member_1_: f32,
    member_2_: f32,
    member_3_: f32,
    member_4_: f32,
    member_5_: f32,
}

struct type_32_ {
    member: array<f32, 4>,
}

struct type_33_ {
    member: type_32_,
    member_1_: type_32_,
    member_2_: type_32_,
}

struct type_36_ {
    member: i32,
    member_1_: i32,
}

struct type_37_ {
    member: u32,
    member_1_: i32,
}

var<private> wg_id_1_: vec3<u32>;
var<private> lid_1_: u32;
var<private> num_wg_1_: vec3<u32>;
@group(0) @binding(0) 
var<uniform> uniforms: type_18_;
@group(0) @binding(1) 
var<storage> core_inputs: type_7_;
@group(0) @binding(2) 
var<storage> quad_params: type_7_;
var<workgroup> scan_scratch: array<f32, 1536>;
@group(0) @binding(3) 
var<storage, read_write> tile_checkpoints: type_7_;
@group(0) @binding(4) 
var<storage, read_write> feature_outputs: type_7_;
var<workgroup> aux_scratch: array<f32, 256>;
var<workgroup> lane_buf: array<f32, 2048>;

fn function_() {
    var local: array<f32, 4>;
    var local_1_: array<f32, 4>;
    var local_2_: array<f32, 4>;
    var local_3_: array<f32, 4>;
    var local_4_: array<f32, 4>;
    var local_5_: array<f32, 4>;
    var local_6_: array<f32, 4>;
    var local_7_: array<f32, 4>;
    var local_8_: array<f32, 4>;
    var local_9_: array<f32, 4>;
    var local_10_: array<f32, 4>;
    var local_11_: array<f32, 4>;
    var local_12_: array<array<u32, 4>, 4>;
    var local_13_: array<f32, 4>;
    var local_14_: array<f32, 4>;
    var local_15_: array<f32, 4>;
    var local_16_: array<f32, 4>;
    var local_17_: array<f32, 4>;
    var local_18_: array<f32, 4>;
    var local_19_: array<f32, 4>;
    var local_20_: array<f32, 4>;
    var local_21_: array<f32, 4>;
    var local_22_: array<f32, 4>;
    var phi_303_: u32;
    var phi_304_: u32;
    var phi_321_: bool;
    var phi_329_: bool;
    var phi_339_: u32;
    var phi_370_: u32;
    var phi_381_: u32;
    var phi_384_: u32;
    var phi_382_: u32;
    var phi_385_: u32;
    var phi_396_: u32;
    var phi_399_: u32;
    var phi_401_: u32;
    var phi_403_: u32;
    var phi_417_: u32;
    var phi_418_: u32;
    var phi_397_: u32;
    var phi_400_: u32;
    var phi_402_: u32;
    var phi_404_: u32;
    var local_23_: u32;
    var phi_422_: u32;
    var phi_423_: u32;
    var phi_437_: u32;
    var phi_438_: u32;
    var phi_452_: vec4<f32>;
    var phi_465_: vec4<f32>;
    var phi_478_: vec4<f32>;
    var phi_491_: vec4<f32>;
    var phi_504_: vec4<f32>;
    var phi_517_: vec4<f32>;
    var phi_530_: vec4<f32>;
    var phi_543_: vec4<f32>;
    var phi_556_: vec4<f32>;
    var phi_569_: vec4<f32>;
    var phi_582_: vec4<f32>;
    var phi_595_: vec4<f32>;
    var phi_608_: vec4<f32>;
    var phi_621_: vec4<f32>;
    var phi_634_: vec4<f32>;
    var phi_647_: vec4<f32>;
    var phi_660_: vec4<f32>;
    var phi_673_: vec4<f32>;
    var phi_686_: vec4<f32>;
    var phi_699_: vec4<f32>;
    var phi_712_: vec4<f32>;
    var phi_725_: vec4<f32>;
    var phi_738_: vec4<f32>;
    var phi_751_: vec4<f32>;
    var phi_764_: vec4<f32>;
    var phi_777_: vec4<f32>;
    var phi_790_: vec4<f32>;
    var phi_803_: vec4<f32>;
    var phi_830_: bool;
    var phi_836_: f32;
    var phi_837_: f32;
    var phi_844_: f32;
    var phi_870_: bool;
    var phi_876_: f32;
    var phi_877_: f32;
    var phi_884_: f32;
    var phi_910_: bool;
    var phi_916_: f32;
    var phi_917_: f32;
    var phi_924_: f32;
    var phi_950_: bool;
    var phi_956_: f32;
    var phi_957_: f32;
    var phi_964_: f32;
    var phi_1043_: bool;
    var phi_1049_: f32;
    var phi_1050_: f32;
    var phi_1051_: f32;
    var phi_1109_: bool;
    var phi_1115_: f32;
    var phi_1116_: f32;
    var phi_1117_: f32;
    var phi_1175_: bool;
    var phi_1181_: f32;
    var phi_1182_: f32;
    var phi_1183_: f32;
    var phi_1241_: bool;
    var phi_1247_: f32;
    var phi_1248_: f32;
    var phi_1249_: f32;
    var phi_1308_: bool;
    var phi_1314_: f32;
    var phi_1315_: f32;
    var phi_1316_: f32;
    var phi_1374_: bool;
    var phi_1380_: f32;
    var phi_1381_: f32;
    var phi_1382_: f32;
    var phi_1440_: bool;
    var phi_1446_: f32;
    var phi_1447_: f32;
    var phi_1448_: f32;
    var phi_1506_: bool;
    var phi_1512_: f32;
    var phi_1513_: f32;
    var phi_1514_: f32;
    var phi_1572_: bool;
    var phi_1578_: f32;
    var phi_1579_: f32;
    var phi_1580_: f32;
    var phi_1638_: bool;
    var phi_1644_: f32;
    var phi_1645_: f32;
    var phi_1646_: f32;
    var phi_1704_: bool;
    var phi_1710_: f32;
    var phi_1711_: f32;
    var phi_1712_: f32;
    var phi_1770_: bool;
    var phi_1776_: f32;
    var phi_1777_: f32;
    var phi_1778_: f32;
    var phi_1836_: bool;
    var phi_1842_: f32;
    var phi_1843_: f32;
    var phi_1844_: f32;
    var phi_1902_: bool;
    var phi_1908_: f32;
    var phi_1909_: f32;
    var phi_1910_: f32;
    var phi_1968_: bool;
    var phi_1974_: f32;
    var phi_1975_: f32;
    var phi_1976_: f32;
    var phi_2034_: bool;
    var phi_2040_: f32;
    var phi_2041_: f32;
    var phi_2042_: f32;
    var phi_2101_: bool;
    var phi_2107_: f32;
    var phi_2108_: f32;
    var phi_2109_: f32;
    var phi_2167_: bool;
    var phi_2173_: f32;
    var phi_2174_: f32;
    var phi_2175_: f32;
    var phi_2233_: bool;
    var phi_2239_: f32;
    var phi_2240_: f32;
    var phi_2241_: f32;
    var phi_2299_: bool;
    var phi_2305_: f32;
    var phi_2306_: f32;
    var phi_2307_: f32;
    var phi_2366_: bool;
    var phi_2372_: f32;
    var phi_2373_: f32;
    var phi_2374_: f32;
    var phi_2432_: bool;
    var phi_2438_: f32;
    var phi_2439_: f32;
    var phi_2440_: f32;
    var phi_2498_: bool;
    var phi_2504_: f32;
    var phi_2505_: f32;
    var phi_2506_: f32;
    var phi_2564_: bool;
    var phi_2570_: f32;
    var phi_2571_: f32;
    var phi_2572_: f32;
    var phi_2607_: vec4<f32>;
    var phi_2619_: bool;
    var phi_2636_: bool;
    var phi_2653_: bool;
    var phi_2670_: bool;
    var phi_2694_: vec4<f32>;
    var phi_2706_: bool;
    var phi_2723_: bool;
    var phi_2740_: bool;
    var phi_2757_: bool;
    var phi_2781_: vec4<f32>;
    var phi_2793_: bool;
    var phi_2810_: bool;
    var phi_2827_: bool;
    var phi_2844_: bool;
    var phi_2868_: vec4<f32>;
    var phi_2880_: bool;
    var phi_2897_: bool;
    var phi_2914_: bool;
    var phi_2931_: bool;
    var phi_2955_: vec4<f32>;
    var phi_2967_: bool;
    var phi_2984_: bool;
    var phi_3001_: bool;
    var phi_3018_: bool;
    var phi_3042_: vec4<f32>;
    var phi_3054_: bool;
    var phi_3071_: bool;
    var phi_3088_: bool;
    var phi_3105_: bool;
    var phi_3129_: vec4<f32>;
    var phi_3248_: vec4<f32>;
    var phi_3367_: vec4<f32>;
    var phi_3379_: bool;
    var phi_3396_: bool;
    var phi_3413_: bool;
    var phi_3430_: bool;
    var phi_3454_: vec4<f32>;
    var phi_3466_: bool;
    var phi_3483_: bool;
    var phi_3500_: bool;
    var phi_3517_: bool;
    var phi_3541_: vec4<f32>;
    var phi_3553_: bool;
    var phi_3570_: bool;
    var phi_3587_: bool;
    var phi_3604_: bool;
    var phi_3628_: vec4<f32>;
    var phi_3640_: bool;
    var phi_3657_: bool;
    var phi_3674_: bool;
    var phi_3691_: bool;
    var phi_3705_: type_15_;
    var phi_3706_: type_15_;
    var phi_3729_: type_15_;
    var phi_33564_: bool;
    var phi_33983_: bool;
    var phi_33982_: bool;
    var phi_3905_: bool;
    var phi_33981_: bool;
    var phi_3907_: bool;
    var phi_3911_: bool;
    var phi_3912_: bool;
    var phi_33980_: bool;
    var phi_3913_: bool;
    var phi_3916_: bool;
    var phi_3917_: bool;
    var phi_3918_: bool;
    var phi_3928_: bool;
    var phi_3935_: type_15_;
    var phi_3936_: type_15_;
    var phi_3959_: type_15_;
    var phi_33975_: bool;
    var phi_34016_: bool;
    var phi_34013_: bool;
    var phi_3985_: type_15_;
    var phi_3986_: type_15_;
    var phi_4009_: type_15_;
    var phi_4030_: bool;
    var phi_4078_: bool;
    var phi_4094_: bool;
    var phi_4110_: bool;
    var phi_4126_: bool;
    var phi_4185_: bool;
    var phi_4201_: bool;
    var phi_4217_: bool;
    var phi_4233_: bool;
    var phi_4292_: bool;
    var phi_4308_: bool;
    var phi_4324_: bool;
    var phi_4340_: bool;
    var phi_4399_: bool;
    var phi_4415_: bool;
    var phi_4431_: bool;
    var phi_4447_: bool;
    var phi_4506_: bool;
    var phi_4522_: bool;
    var phi_4538_: bool;
    var phi_4554_: bool;
    var phi_4613_: bool;
    var phi_4629_: bool;
    var phi_4645_: bool;
    var phi_4661_: bool;
    var phi_4720_: bool;
    var phi_4736_: bool;
    var phi_4752_: bool;
    var phi_4768_: bool;
    var phi_4827_: bool;
    var phi_4843_: bool;
    var phi_4859_: bool;
    var phi_4875_: bool;
    var phi_4934_: bool;
    var phi_4950_: bool;
    var phi_4966_: bool;
    var phi_4982_: bool;
    var phi_5041_: bool;
    var phi_5057_: bool;
    var phi_5073_: bool;
    var phi_5089_: bool;
    var phi_5148_: bool;
    var phi_5164_: bool;
    var phi_5180_: bool;
    var phi_5196_: bool;
    var phi_5255_: bool;
    var phi_5271_: bool;
    var phi_5287_: bool;
    var phi_5303_: bool;
    var phi_34010_: bool;
    var phi_5322_: type_15_;
    var phi_5323_: type_15_;
    var phi_5346_: type_15_;
    var phi_5361_: u32;
    var phi_5390_: vec4<f32>;
    var phi_5403_: vec4<f32>;
    var phi_5404_: vec4<f32>;
    var phi_5405_: vec4<f32>;
    var phi_34005_: bool;
    var phi_5408_: type_15_;
    var phi_5409_: type_15_;
    var phi_5432_: type_15_;
    var phi_5450_: f32;
    var phi_5461_: f32;
    var phi_5637_: f32;
    var phi_5648_: f32;
    var phi_5659_: f32;
    var phi_5671_: f32;
    var phi_5682_: f32;
    var phi_5693_: f32;
    var phi_5704_: f32;
    var phi_5919_: f32;
    var phi_6437_: f32;
    var phi_6448_: bool;
    var phi_6454_: f32;
    var phi_6459_: u32;
    var phi_6465_: u32;
    var phi_7584_: f32;
    var phi_7589_: f32;
    var phi_7606_: f32;
    var phi_7607_: f32;
    var phi_7608_: f32;
    var phi_7609_: f32;
    var phi_7626_: f32;
    var phi_7629_: f32;
    var phi_7631_: f32;
    var phi_7633_: f32;
    var phi_7635_: u32;
    var phi_7637_: f32;
    var phi_7639_: f32;
    var phi_7678_: f32;
    var phi_7679_: f32;
    var phi_7627_: f32;
    var phi_7630_: f32;
    var phi_7632_: f32;
    var phi_7634_: f32;
    var phi_7636_: u32;
    var phi_7638_: f32;
    var phi_7640_: f32;
    var phi_33984_: bool;
    var phi_7731_: f32;
    var phi_7732_: f32;
    var phi_7742_: u32;
    var phi_7761_: array<f32, 2>;
    var phi_8005_: bool;
    var phi_8028_: bool;
    var phi_8056_: bool;
    var phi_8080_: bool;
    var phi_6474_: u32;
    var phi_6480_: u32;
    var phi_23554_: bool;
    var phi_23614_: bool;
    var phi_23674_: bool;
    var phi_6625_: f32;
    var phi_6630_: f32;
    var phi_6647_: f32;
    var phi_6648_: f32;
    var phi_6649_: f32;
    var phi_6650_: f32;
    var phi_6667_: f32;
    var phi_6670_: f32;
    var phi_6672_: f32;
    var phi_6674_: f32;
    var phi_6676_: u32;
    var phi_6678_: f32;
    var phi_6680_: f32;
    var phi_6719_: f32;
    var phi_6720_: f32;
    var phi_6668_: f32;
    var phi_6671_: f32;
    var phi_6673_: f32;
    var phi_6675_: f32;
    var phi_6677_: u32;
    var phi_6679_: f32;
    var phi_6681_: f32;
    var phi_34136_: bool;
    var phi_6772_: f32;
    var phi_6773_: f32;
    var phi_6783_: u32;
    var phi_6802_: array<f32, 2>;
    var phi_6859_: type_30_;
    var phi_6937_: u32;
    var phi_6940_: type_30_;
    var phi_7042_: type_30_;
    var phi_6938_: u32;
    var phi_6941_: type_30_;
    var phi_34173_: bool;
    var phi_7166_: array<f32, 2>;
    var phi_7178_: u32;
    var phi_7242_: array<f32, 2>;
    var phi_7324_: bool;
    var phi_7347_: bool;
    var phi_7371_: bool;
    var phi_7395_: bool;
    var phi_7423_: bool;
    var phi_7447_: bool;
    var phi_7471_: bool;
    var phi_7495_: bool;
    var phi_34188_: bool;
    var phi_34187_: bool;
    var phi_34186_: bool;
    var phi_34253_: bool;
    var phi_8095_: type_15_;
    var phi_8096_: type_15_;
    var phi_8119_: type_15_;
    var phi_8143_: f32;
    var phi_8154_: f32;
    var phi_8165_: f32;
    var phi_8176_: f32;
    var phi_8187_: f32;
    var phi_8198_: f32;
    var phi_8375_: bool;
    var phi_8381_: f32;
    var phi_8382_: f32;
    var phi_8389_: f32;
    var phi_8414_: bool;
    var phi_8420_: f32;
    var phi_8421_: f32;
    var phi_8428_: f32;
    var phi_8453_: bool;
    var phi_8459_: f32;
    var phi_8460_: f32;
    var phi_8467_: f32;
    var phi_8492_: bool;
    var phi_8498_: f32;
    var phi_8499_: f32;
    var phi_8506_: f32;
    var phi_8531_: bool;
    var phi_8537_: f32;
    var phi_8538_: f32;
    var phi_8545_: f32;
    var phi_8647_: f32;
    var phi_9147_: bool;
    var phi_9194_: bool;
    var phi_9211_: bool;
    var phi_23734_: bool;
    var phi_9224_: f32;
    var phi_9241_: f32;
    var phi_9360_: bool;
    var phi_9366_: f32;
    var phi_9367_: f32;
    var phi_9286_: f32;
    var phi_9288_: f32;
    var phi_9289_: bool;
    var phi_9368_: f32;
    var phi_9379_: bool;
    var phi_23749_: bool;
    var phi_9533_: bool;
    var phi_9539_: f32;
    var phi_9540_: f32;
    var phi_9459_: f32;
    var phi_9461_: f32;
    var phi_9462_: bool;
    var phi_9482_: f32;
    var phi_9541_: f32;
    var phi_9554_: f32;
    var phi_9568_: bool;
    var phi_9585_: bool;
    var phi_9593_: type_29_;
    var phi_9634_: u32;
    var phi_9637_: type_29_;
    var phi_9677_: type_29_;
    var phi_9635_: u32;
    var phi_9638_: type_29_;
    var phi_34227_: bool;
    var local_24_: type_29_;
    var local_25_: type_29_;
    var phi_9713_: u32;
    var phi_9734_: f32;
    var phi_9748_: bool;
    var phi_9779_: bool;
    var phi_9806_: bool;
    var phi_34333_: bool;
    var phi_34332_: bool;
    var phi_34331_: bool;
    var phi_15861_: f32;
    var phi_15872_: f32;
    var phi_15883_: f32;
    var phi_15894_: f32;
    var phi_15905_: f32;
    var phi_15916_: f32;
    var phi_16093_: bool;
    var phi_16099_: f32;
    var phi_16100_: f32;
    var phi_16107_: f32;
    var phi_16132_: bool;
    var phi_16138_: f32;
    var phi_16139_: f32;
    var phi_16146_: f32;
    var phi_16171_: bool;
    var phi_16177_: f32;
    var phi_16178_: f32;
    var phi_16185_: f32;
    var phi_16210_: bool;
    var phi_16216_: f32;
    var phi_16217_: f32;
    var phi_16224_: f32;
    var phi_16249_: bool;
    var phi_16255_: f32;
    var phi_16256_: f32;
    var phi_16263_: f32;
    var phi_16380_: f32;
    var phi_16880_: bool;
    var phi_16906_: u32;
    var phi_16916_: type_15_;
    var phi_16919_: f32;
    var phi_16917_: type_15_;
    var phi_16942_: type_15_;
    var phi_16987_: bool;
    var phi_23764_: bool;
    var phi_23824_: bool;
    var phi_23884_: bool;
    var phi_23944_: bool;
    var phi_24004_: bool;
    var phi_24064_: bool;
    var phi_24124_: bool;
    var phi_24184_: bool;
    var phi_17436_: bool;
    var phi_16920_: f32;
    var phi_34345_: bool;
    var local_26_: f32;
    var phi_17494_: bool;
    var phi_34940_: bool;
    var phi_34939_: bool;
    var phi_34478_: bool;
    var phi_9824_: type_15_;
    var phi_9825_: type_15_;
    var phi_9848_: type_15_;
    var phi_9872_: f32;
    var phi_9883_: f32;
    var phi_9894_: f32;
    var phi_9905_: f32;
    var phi_9916_: f32;
    var phi_9927_: f32;
    var phi_10104_: bool;
    var phi_10110_: f32;
    var phi_10111_: f32;
    var phi_10118_: f32;
    var phi_10143_: bool;
    var phi_10149_: f32;
    var phi_10150_: f32;
    var phi_10157_: f32;
    var phi_10182_: bool;
    var phi_10188_: f32;
    var phi_10189_: f32;
    var phi_10196_: f32;
    var phi_10221_: bool;
    var phi_10227_: f32;
    var phi_10228_: f32;
    var phi_10235_: f32;
    var phi_10260_: bool;
    var phi_10266_: f32;
    var phi_10267_: f32;
    var phi_10274_: f32;
    var phi_10391_: f32;
    var phi_10891_: bool;
    var phi_10918_: f32;
    var phi_10938_: f32;
    var phi_34450_: bool;
    var phi_10969_: type_15_;
    var phi_10972_: f32;
    var phi_10974_: bool;
    var phi_10970_: type_15_;
    var phi_10997_: type_15_;
    var phi_11020_: f32;
    var phi_11048_: bool;
    var phi_24244_: bool;
    var phi_24304_: bool;
    var phi_24364_: bool;
    var phi_24424_: bool;
    var phi_24484_: bool;
    var phi_24544_: bool;
    var phi_24604_: bool;
    var phi_24664_: bool;
    var phi_11497_: bool;
    var phi_11545_: bool;
    var phi_11561_: bool;
    var phi_11577_: bool;
    var phi_11594_: bool;
    var phi_24724_: bool;
    var phi_11607_: f32;
    var phi_11624_: f32;
    var phi_11743_: bool;
    var phi_11749_: f32;
    var phi_11750_: f32;
    var phi_11669_: f32;
    var phi_11671_: f32;
    var phi_11672_: bool;
    var phi_11751_: f32;
    var phi_11883_: f32;
    var phi_11891_: f32;
    var phi_12020_: bool;
    var phi_12026_: f32;
    var phi_12027_: f32;
    var phi_11946_: f32;
    var phi_11948_: f32;
    var phi_11949_: bool;
    var phi_11969_: f32;
    var phi_12028_: f32;
    var phi_12031_: type_29_;
    var phi_24754_: bool;
    var phi_12148_: bool;
    var phi_24814_: bool;
    var phi_12113_: bool;
    var phi_12154_: f32;
    var phi_12155_: f32;
    var phi_12156_: f32;
    var phi_12157_: bool;
    var phi_12163_: f32;
    var phi_12165_: f32;
    var phi_12166_: bool;
    var phi_12171_: f32;
    var phi_12209_: u32;
    var phi_12210_: u32;
    var phi_34441_: bool;
    var phi_12269_: type_29_;
    var phi_12297_: u32;
    var phi_12300_: type_29_;
    var phi_12340_: type_29_;
    var phi_12298_: u32;
    var phi_12301_: type_29_;
    var phi_34625_: bool;
    var local_27_: type_29_;
    var local_28_: type_29_;
    var phi_12376_: u32;
    var phi_34640_: bool;
    var phi_12398_: type_36_;
    var phi_12401_: f32;
    var phi_12403_: f32;
    var phi_12405_: bool;
    var phi_12407_: bool;
    var phi_12434_: type_37_;
    var phi_12399_: type_36_;
    var phi_12448_: type_37_;
    var phi_12580_: bool;
    var phi_12586_: f32;
    var phi_12587_: f32;
    var phi_12506_: f32;
    var phi_12508_: f32;
    var phi_12509_: bool;
    var phi_12529_: f32;
    var phi_12588_: f32;
    var phi_12589_: f32;
    var phi_12610_: f32;
    var phi_12638_: bool;
    var phi_24874_: bool;
    var phi_24934_: bool;
    var phi_24994_: bool;
    var phi_25054_: bool;
    var phi_25114_: bool;
    var phi_25174_: bool;
    var phi_25234_: bool;
    var phi_25294_: bool;
    var phi_13087_: bool;
    var phi_25384_: bool;
    var phi_13694_: bool;
    var phi_25444_: bool;
    var phi_13659_: bool;
    var phi_13700_: f32;
    var phi_13701_: f32;
    var phi_13702_: f32;
    var phi_13703_: bool;
    var phi_13709_: f32;
    var phi_13711_: f32;
    var phi_13712_: bool;
    var phi_13717_: f32;
    var phi_13755_: u32;
    var phi_13756_: u32;
    var phi_34631_: bool;
    var phi_13812_: bool;
    var phi_13830_: bool;
    var phi_34732_: bool;
    var phi_13832_: f32;
    var phi_13833_: f32;
    var phi_13834_: bool;
    var phi_13835_: bool;
    var phi_34731_: bool;
    var phi_12402_: f32;
    var phi_12404_: f32;
    var phi_12406_: bool;
    var phi_12408_: bool;
    var phi_34730_: bool;
    var phi_34739_: bool;
    var phi_13836_: f32;
    var phi_13837_: bool;
    var phi_34738_: bool;
    var phi_13838_: f32;
    var phi_13839_: bool;
    var phi_34737_: bool;
    var phi_10973_: f32;
    var phi_10975_: bool;
    var phi_34736_: bool;
    var phi_13853_: f32;
    var local_29_: f32;
    var phi_13881_: bool;
    var phi_25504_: bool;
    var phi_25564_: bool;
    var phi_25624_: bool;
    var phi_25684_: bool;
    var phi_25744_: bool;
    var phi_25804_: bool;
    var phi_25864_: bool;
    var phi_25924_: bool;
    var phi_14330_: bool;
    var phi_14378_: bool;
    var phi_14394_: bool;
    var phi_14410_: bool;
    var phi_14427_: bool;
    var phi_25984_: bool;
    var phi_14440_: f32;
    var phi_14457_: f32;
    var phi_14576_: bool;
    var phi_14582_: f32;
    var phi_14583_: f32;
    var phi_14502_: f32;
    var phi_14504_: f32;
    var phi_14505_: bool;
    var phi_14584_: f32;
    var phi_14716_: f32;
    var phi_14724_: f32;
    var phi_14853_: bool;
    var phi_14859_: f32;
    var phi_14860_: f32;
    var phi_14779_: f32;
    var phi_14781_: f32;
    var phi_14782_: bool;
    var phi_14802_: f32;
    var phi_14861_: f32;
    var phi_14864_: type_29_;
    var local_30_: f32;
    var local_31_: f32;
    var local_32_: f32;
    var phi_26014_: bool;
    var phi_14980_: bool;
    var phi_26074_: bool;
    var phi_14945_: bool;
    var phi_14986_: f32;
    var phi_14987_: f32;
    var phi_14988_: f32;
    var phi_14989_: bool;
    var phi_14995_: f32;
    var phi_14997_: f32;
    var phi_14998_: bool;
    var phi_15003_: f32;
    var phi_15041_: u32;
    var phi_15042_: u32;
    var phi_34740_: bool;
    var phi_15794_: bool;
    var phi_15825_: bool;
    var phi_15121_: u32;
    var phi_15131_: type_15_;
    var phi_15134_: f32;
    var phi_15132_: type_15_;
    var phi_15157_: type_15_;
    var phi_15202_: bool;
    var phi_26134_: bool;
    var phi_26194_: bool;
    var phi_26254_: bool;
    var phi_26314_: bool;
    var phi_26374_: bool;
    var phi_26434_: bool;
    var phi_26494_: bool;
    var phi_26554_: bool;
    var phi_15651_: bool;
    var phi_15135_: f32;
    var phi_34868_: bool;
    var local_33_: f32;
    var phi_15709_: bool;
    var phi_34931_: bool;
    var phi_34922_: bool;
    var phi_34921_: bool;
    var phi_34920_: bool;
    var phi_34919_: bool;
    var phi_34938_: bool;
    var phi_17531_: type_15_;
    var phi_17532_: type_15_;
    var phi_17555_: type_15_;
    var phi_34934_: bool;
    var phi_26614_: bool;
    var phi_26629_: bool;
    var phi_26644_: bool;
    var phi_26659_: bool;
    var phi_26674_: bool;
    var phi_26689_: bool;
    var phi_26704_: bool;
    var phi_26719_: bool;
    var phi_26734_: bool;
    var phi_26749_: bool;
    var phi_26764_: bool;
    var phi_26779_: bool;
    var phi_26794_: bool;
    var phi_26809_: bool;
    var phi_26824_: bool;
    var phi_26839_: bool;
    var phi_26854_: bool;
    var phi_26869_: bool;
    var phi_26884_: bool;
    var phi_26899_: bool;
    var phi_26914_: bool;
    var phi_26929_: bool;
    var phi_26944_: bool;
    var phi_26959_: bool;
    var phi_17875_: bool;
    var phi_17892_: bool;
    var phi_17909_: bool;
    var phi_17926_: bool;
    var phi_26974_: bool;
    var phi_26989_: bool;
    var phi_27004_: bool;
    var phi_27019_: bool;
    var phi_27034_: bool;
    var phi_27049_: bool;
    var phi_27064_: bool;
    var phi_27079_: bool;
    var phi_27094_: bool;
    var phi_27109_: bool;
    var phi_27124_: bool;
    var phi_27139_: bool;
    var phi_27154_: bool;
    var phi_27169_: bool;
    var phi_27184_: bool;
    var phi_27199_: bool;
    var phi_27214_: bool;
    var phi_27229_: bool;
    var phi_27244_: bool;
    var phi_27259_: bool;
    var phi_27274_: bool;
    var phi_27289_: bool;
    var phi_27304_: bool;
    var phi_27319_: bool;
    var phi_27334_: bool;
    var phi_27349_: bool;
    var phi_27364_: bool;
    var phi_27379_: bool;
    var phi_27394_: bool;
    var phi_27409_: bool;
    var phi_27424_: bool;
    var phi_27439_: bool;
    var phi_27454_: bool;
    var phi_27469_: bool;
    var phi_27484_: bool;
    var phi_27499_: bool;
    var phi_27514_: bool;
    var phi_27529_: bool;
    var phi_27544_: bool;
    var phi_27559_: bool;
    var phi_27574_: bool;
    var phi_27589_: bool;
    var phi_27604_: bool;
    var phi_27619_: bool;
    var phi_27634_: bool;
    var phi_27649_: bool;
    var phi_27664_: bool;
    var phi_27679_: bool;
    var phi_27694_: bool;
    var phi_27709_: bool;
    var phi_27724_: bool;
    var phi_27739_: bool;
    var phi_18210_: bool;
    var phi_18227_: bool;
    var phi_18244_: bool;
    var phi_18261_: bool;
    var phi_27754_: bool;
    var phi_27769_: bool;
    var phi_27784_: bool;
    var phi_27799_: bool;
    var phi_27814_: bool;
    var phi_27829_: bool;
    var phi_27844_: bool;
    var phi_27859_: bool;
    var phi_27874_: bool;
    var phi_27889_: bool;
    var phi_27904_: bool;
    var phi_27919_: bool;
    var phi_27934_: bool;
    var phi_27949_: bool;
    var phi_27964_: bool;
    var phi_27979_: bool;
    var phi_27994_: bool;
    var phi_28009_: bool;
    var phi_28024_: bool;
    var phi_28039_: bool;
    var phi_28054_: bool;
    var phi_28069_: bool;
    var phi_28084_: bool;
    var phi_28099_: bool;
    var phi_28114_: bool;
    var phi_28129_: bool;
    var phi_28144_: bool;
    var phi_28159_: bool;
    var phi_28174_: bool;
    var phi_28189_: bool;
    var phi_28204_: bool;
    var phi_28219_: bool;
    var phi_28234_: bool;
    var phi_28249_: bool;
    var phi_28264_: bool;
    var phi_28279_: bool;
    var phi_28294_: bool;
    var phi_28309_: bool;
    var phi_28324_: bool;
    var phi_28339_: bool;
    var phi_28354_: bool;
    var phi_28369_: bool;
    var phi_28384_: bool;
    var phi_28399_: bool;
    var phi_18559_: type_15_;
    var phi_18560_: type_15_;
    var phi_18583_: type_15_;
    var phi_34943_: bool;
    var phi_35248_: bool;
    var phi_18622_: type_32_;
    var phi_18623_: type_32_;
    var phi_18624_: type_32_;
    var phi_18625_: type_32_;
    var phi_18626_: type_32_;
    var phi_18627_: type_32_;
    var phi_18628_: type_32_;
    var phi_18629_: type_32_;
    var phi_35247_: bool;
    var phi_18630_: type_32_;
    var phi_18631_: type_32_;
    var phi_18632_: type_32_;
    var phi_18633_: type_32_;
    var phi_18634_: type_32_;
    var phi_18635_: type_32_;
    var phi_18636_: type_32_;
    var phi_18637_: type_32_;
    var phi_18714_: type_15_;
    var phi_18715_: type_15_;
    var phi_18738_: type_15_;
    var phi_35243_: bool;
    var phi_18651_: type_15_;
    var phi_18652_: type_15_;
    var phi_18675_: type_15_;
    var phi_35249_: bool;
    var phi_36215_: bool;
    var phi_28414_: bool;
    var phi_28429_: bool;
    var phi_28444_: bool;
    var phi_28459_: bool;
    var phi_28474_: bool;
    var phi_28489_: bool;
    var phi_28504_: bool;
    var phi_28519_: bool;
    var phi_28534_: bool;
    var phi_28549_: bool;
    var phi_28564_: bool;
    var phi_28579_: bool;
    var phi_28594_: bool;
    var phi_28609_: bool;
    var phi_28624_: bool;
    var phi_28639_: bool;
    var phi_28654_: bool;
    var phi_28669_: bool;
    var phi_28684_: bool;
    var phi_28699_: bool;
    var phi_28714_: bool;
    var phi_28729_: bool;
    var phi_28744_: bool;
    var phi_28759_: bool;
    var phi_28774_: bool;
    var phi_28789_: bool;
    var phi_28804_: bool;
    var phi_28819_: bool;
    var phi_28834_: bool;
    var phi_28849_: bool;
    var phi_28864_: bool;
    var phi_28879_: bool;
    var phi_28894_: bool;
    var phi_28909_: bool;
    var phi_28924_: bool;
    var phi_28939_: bool;
    var phi_28954_: bool;
    var phi_28969_: bool;
    var phi_28984_: bool;
    var phi_28999_: bool;
    var phi_29014_: bool;
    var phi_29029_: bool;
    var phi_29044_: bool;
    var phi_29059_: bool;
    var phi_29074_: bool;
    var phi_29089_: bool;
    var phi_29104_: bool;
    var phi_29119_: bool;
    var phi_29134_: bool;
    var phi_29149_: bool;
    var phi_29164_: bool;
    var phi_29179_: bool;
    var phi_19492_: bool;
    var phi_19494_: bool;
    var phi_19495_: bool;
    var phi_19496_: bool;
    var phi_19497_: bool;
    var phi_29194_: bool;
    var phi_29209_: bool;
    var phi_29224_: bool;
    var phi_29239_: bool;
    var phi_29254_: bool;
    var phi_29269_: bool;
    var phi_29284_: bool;
    var phi_29299_: bool;
    var phi_29314_: bool;
    var phi_29329_: bool;
    var phi_29344_: bool;
    var phi_29359_: bool;
    var phi_29374_: bool;
    var phi_29389_: bool;
    var phi_29404_: bool;
    var phi_29419_: bool;
    var phi_29434_: bool;
    var phi_29449_: bool;
    var phi_29464_: bool;
    var phi_29479_: bool;
    var phi_29494_: bool;
    var phi_29509_: bool;
    var phi_29524_: bool;
    var phi_29539_: bool;
    var phi_29554_: bool;
    var phi_29569_: bool;
    var phi_29584_: bool;
    var phi_29599_: bool;
    var phi_29614_: bool;
    var phi_29629_: bool;
    var phi_29644_: bool;
    var phi_29659_: bool;
    var phi_29674_: bool;
    var phi_29689_: bool;
    var phi_29704_: bool;
    var phi_29719_: bool;
    var phi_29734_: bool;
    var phi_29749_: bool;
    var phi_29764_: bool;
    var phi_29779_: bool;
    var phi_29794_: bool;
    var phi_29809_: bool;
    var phi_29824_: bool;
    var phi_29839_: bool;
    var phi_29854_: bool;
    var phi_29869_: bool;
    var phi_29884_: bool;
    var phi_29899_: bool;
    var phi_29914_: bool;
    var phi_29929_: bool;
    var phi_29944_: bool;
    var phi_29959_: bool;
    var phi_30214_: bool;
    var phi_30229_: bool;
    var phi_30244_: bool;
    var phi_30259_: bool;
    var phi_19907_: bool;
    var phi_19909_: bool;
    var phi_19910_: bool;
    var phi_19911_: bool;
    var phi_19912_: bool;
    var phi_30274_: bool;
    var phi_30289_: bool;
    var phi_30304_: bool;
    var phi_30319_: bool;
    var phi_20149_: type_32_;
    var phi_20185_: type_33_;
    var phi_30334_: bool;
    var phi_30349_: bool;
    var phi_30364_: bool;
    var phi_30379_: bool;
    var phi_30394_: bool;
    var phi_30409_: bool;
    var phi_30424_: bool;
    var phi_30439_: bool;
    var phi_30454_: bool;
    var phi_30469_: bool;
    var phi_30484_: bool;
    var phi_30499_: bool;
    var phi_30514_: bool;
    var phi_30529_: bool;
    var phi_30544_: bool;
    var phi_30559_: bool;
    var phi_30574_: bool;
    var phi_30589_: bool;
    var phi_30604_: bool;
    var phi_30619_: bool;
    var phi_30634_: bool;
    var phi_30649_: bool;
    var phi_30664_: bool;
    var phi_30679_: bool;
    var phi_30694_: bool;
    var phi_30709_: bool;
    var phi_30724_: bool;
    var phi_30739_: bool;
    var phi_30754_: bool;
    var phi_30769_: bool;
    var phi_30784_: bool;
    var phi_30799_: bool;
    var phi_30814_: bool;
    var phi_30829_: bool;
    var phi_30844_: bool;
    var phi_30859_: bool;
    var phi_30874_: bool;
    var phi_30889_: bool;
    var phi_30904_: bool;
    var phi_30919_: bool;
    var phi_30934_: bool;
    var phi_30949_: bool;
    var phi_30964_: bool;
    var phi_30979_: bool;
    var phi_30994_: bool;
    var phi_31009_: bool;
    var phi_31024_: bool;
    var phi_31039_: bool;
    var phi_31054_: bool;
    var phi_31069_: bool;
    var phi_31084_: bool;
    var phi_31099_: bool;
    var phi_20904_: bool;
    var phi_20906_: bool;
    var phi_20907_: bool;
    var phi_20908_: bool;
    var phi_20909_: bool;
    var phi_31114_: bool;
    var phi_31129_: bool;
    var phi_31144_: bool;
    var phi_31159_: bool;
    var phi_31174_: bool;
    var phi_31189_: bool;
    var phi_31204_: bool;
    var phi_31219_: bool;
    var phi_31234_: bool;
    var phi_31249_: bool;
    var phi_31264_: bool;
    var phi_31279_: bool;
    var phi_31294_: bool;
    var phi_31309_: bool;
    var phi_31324_: bool;
    var phi_31339_: bool;
    var phi_31354_: bool;
    var phi_31369_: bool;
    var phi_31384_: bool;
    var phi_31399_: bool;
    var phi_31414_: bool;
    var phi_31429_: bool;
    var phi_31444_: bool;
    var phi_31459_: bool;
    var phi_31474_: bool;
    var phi_31489_: bool;
    var phi_31504_: bool;
    var phi_31519_: bool;
    var phi_31534_: bool;
    var phi_31549_: bool;
    var phi_31564_: bool;
    var phi_31579_: bool;
    var phi_31594_: bool;
    var phi_31609_: bool;
    var phi_31624_: bool;
    var phi_31639_: bool;
    var phi_31654_: bool;
    var phi_31669_: bool;
    var phi_31684_: bool;
    var phi_31699_: bool;
    var phi_31714_: bool;
    var phi_31729_: bool;
    var phi_31744_: bool;
    var phi_31759_: bool;
    var phi_31774_: bool;
    var phi_31789_: bool;
    var phi_31804_: bool;
    var phi_31819_: bool;
    var phi_31834_: bool;
    var phi_31849_: bool;
    var phi_31864_: bool;
    var phi_31879_: bool;
    var phi_32134_: bool;
    var phi_32149_: bool;
    var phi_32164_: bool;
    var phi_32179_: bool;
    var phi_21319_: bool;
    var phi_21321_: bool;
    var phi_21322_: bool;
    var phi_21323_: bool;
    var phi_21324_: bool;
    var phi_32194_: bool;
    var phi_32209_: bool;
    var phi_32224_: bool;
    var phi_32239_: bool;
    var phi_21561_: type_32_;
    var phi_21597_: type_33_;
    var phi_32254_: bool;
    var phi_32269_: bool;
    var phi_32284_: bool;
    var phi_32299_: bool;
    var phi_32314_: bool;
    var phi_32329_: bool;
    var phi_32344_: bool;
    var phi_32359_: bool;
    var phi_32374_: bool;
    var phi_32389_: bool;
    var phi_32404_: bool;
    var phi_32419_: bool;
    var phi_32434_: bool;
    var phi_32449_: bool;
    var phi_32464_: bool;
    var phi_32479_: bool;
    var phi_21702_: bool;
    var phi_21719_: bool;
    var phi_21736_: bool;
    var phi_21753_: bool;
    var phi_32494_: bool;
    var phi_32509_: bool;
    var phi_32524_: bool;
    var phi_32539_: bool;
    var phi_32554_: bool;
    var phi_32569_: bool;
    var phi_32584_: bool;
    var phi_32599_: bool;
    var phi_32614_: bool;
    var phi_32629_: bool;
    var phi_32644_: bool;
    var phi_32659_: bool;
    var phi_32674_: bool;
    var phi_32689_: bool;
    var phi_32704_: bool;
    var phi_32719_: bool;
    var phi_32734_: bool;
    var phi_32749_: bool;
    var phi_32764_: bool;
    var phi_32779_: bool;
    var phi_32794_: bool;
    var phi_32809_: bool;
    var phi_32824_: bool;
    var phi_32839_: bool;
    var phi_32854_: bool;
    var phi_32869_: bool;
    var phi_32884_: bool;
    var phi_32899_: bool;
    var phi_32914_: bool;
    var phi_32929_: bool;
    var phi_32944_: bool;
    var phi_32959_: bool;
    var phi_21972_: bool;
    var phi_21989_: bool;
    var phi_22006_: bool;
    var phi_22023_: bool;
    var phi_32974_: bool;
    var phi_32989_: bool;
    var phi_33004_: bool;
    var phi_33019_: bool;
    var phi_33034_: bool;
    var phi_33049_: bool;
    var phi_33064_: bool;
    var phi_33079_: bool;
    var phi_33094_: bool;
    var phi_33109_: bool;
    var phi_33124_: bool;
    var phi_33139_: bool;
    var phi_33154_: bool;
    var phi_33169_: bool;
    var phi_33184_: bool;
    var phi_33199_: bool;
    var phi_22225_: bool;
    var phi_22241_: bool;
    var phi_22257_: bool;
    var phi_22273_: bool;
    var phi_22297_: bool;
    var phi_22313_: bool;
    var phi_22329_: bool;
    var phi_22345_: bool;
    var phi_33214_: bool;
    var phi_33229_: bool;
    var phi_33244_: bool;
    var phi_33259_: bool;
    var phi_33274_: bool;
    var phi_33289_: bool;
    var phi_33304_: bool;
    var phi_33319_: bool;
    var phi_33334_: bool;
    var phi_33349_: bool;
    var phi_33364_: bool;
    var phi_33379_: bool;
    var phi_33394_: bool;
    var phi_33409_: bool;
    var phi_33424_: bool;
    var phi_33439_: bool;
    var phi_33454_: bool;
    var phi_33469_: bool;
    var phi_33484_: bool;
    var phi_33499_: bool;
    var phi_33514_: bool;
    var phi_33529_: bool;
    var phi_33544_: bool;
    var phi_33559_: bool;
    var phi_22802_: bool;
    var phi_22819_: bool;
    var phi_22836_: bool;
    var phi_22853_: bool;
    var phi_22873_: bool;
    var phi_22890_: bool;
    var phi_22907_: bool;
    var phi_22924_: bool;
    var phi_22957_: bool;
    var phi_22973_: bool;
    var phi_22989_: bool;
    var phi_23005_: bool;
    var phi_23038_: bool;
    var phi_23054_: bool;
    var phi_23070_: bool;
    var phi_23086_: bool;
    var phi_23114_: bool;
    var phi_23130_: bool;
    var phi_23146_: bool;
    var phi_23162_: bool;
    var phi_23190_: bool;
    var phi_23206_: bool;
    var phi_23222_: bool;
    var phi_23238_: bool;
    var phi_23270_: bool;
    var phi_23286_: bool;
    var phi_23302_: bool;
    var phi_23318_: bool;
    var phi_23350_: bool;
    var phi_23366_: bool;
    var phi_23382_: bool;
    var phi_23398_: bool;
    var phi_23432_: type_15_;
    var phi_23433_: type_15_;
    var phi_23456_: type_15_;
    var phi_35253_: bool;
    var phi_36229_: bool;
    var phi_36228_: bool;
    var phi_36227_: bool;
    var phi_36226_: bool;
    var phi_36225_: bool;
    var phi_36224_: bool;
    var phi_36231_: bool;
    var phi_36230_: bool;
    var local_34_: u32;
    var local_35_: u32;
    var local_36_: f32;
    var local_37_: bool;

    switch bitcast<i32>(0u) {
        default: {
            let _e185_ = wg_id_1_;
            let _e186_ = num_wg_1_;
            let _e187_ = lid_1_;
            let _e189_ = arrayLength((&core_inputs.member));
            let _e191_ = arrayLength((&quad_params.member));
            let _e193_ = arrayLength((&tile_checkpoints.member));
            let _e195_ = arrayLength((&feature_outputs.member));
            let _e196_ = (_e187_ & 255u);
            let _e197_ = (_e196_ & 127u);
            let _e200_ = ((_e196_ >> bitcast<u32>(7i)) != 0u);
            let _e205_ = select(1u, _e186_.y, (1u < _e186_.y));
            let _e209_ = uniforms.member.member_2_;
            let _e211_ = select(1u, _e209_, (1u < _e209_));
            let _e214_ = uniforms.member.member_7_;
            let _e215_ = (_e214_ == 4294967295u);
            if _e215_ {
                phi_304_ = select(16u, _e185_.x, (_e185_.x < _e211_));
            } else {
                let _e216_ = (_e185_.x < 4u);
                if _e216_ {
                    local_12_ = array<array<u32, 4>, 4>(array<u32, 4>(0u, 4u, 8u, 16u), array<u32, 4>(1u, 5u, 9u, 16u), array<u32, 4>(2u, 6u, 16u, 16u), array<u32, 4>(3u, 7u, 16u, 16u));
                    let _e217_ = (_e214_ & 3u);
                    if (_e217_ < 4u) {
                    } else {
                        break;
                    }
                    if _e216_ {
                    } else {
                        break;
                    }
                    let _e221_ = local_12_[_e217_][_e185_.x];
                    phi_303_ = select(16u, _e221_, (_e221_ < _e211_));
                } else {
                    phi_303_ = 16u;
                }
                let _e225_ = phi_303_;
                phi_304_ = _e225_;
            }
            let _e229_ = phi_304_;
            if (_e229_ >= _e211_) {
            } else {
                let _e232_ = ((_e185_.z * _e211_) + _e229_);
                if _e215_ {
                    phi_321_ = false;
                } else {
                    phi_321_ = ((_e214_ & 1073741824u) != 0u);
                }
                let _e236_ = phi_321_;
                if _e215_ {
                    phi_329_ = false;
                } else {
                    phi_329_ = ((_e214_ & 3u) == 0u);
                }
                let _e240_ = phi_329_;
                let _e243_ = uniforms.member.member;
                if (_e243_ > 0u) {
                    phi_339_ = (((_e243_ - 1u) >> bitcast<u32>(8i)) + 1u);
                } else {
                    phi_339_ = 0u;
                }
                let _e250_ = phi_339_;
                let _e253_ = uniforms.member.member_1_;
                let _e255_ = select(1u, _e253_, (1u < _e253_));
                let _e257_ = select(_e253_, _e250_, (_e250_ < _e253_));
                let _e260_ = uniforms.member.member_4_;
                let _e262_ = select(_e260_, _e257_, (_e257_ < _e260_));
                let _e263_ = (_e205_ <= 1u);
                if _e263_ {
                    phi_437_ = _e262_;
                    phi_438_ = _e257_;
                } else {
                    if (_e257_ > _e262_) {
                        phi_370_ = (_e257_ - _e262_);
                    } else {
                        phi_370_ = 0u;
                    }
                    let _e267_ = phi_370_;
                    if (_e267_ == 0u) {
                        phi_423_ = 0u;
                    } else {
                        if _e263_ {
                            phi_422_ = _e267_;
                        } else {
                            let _e269_ = (_e267_ - 1u);
                            phi_381_ = 1u;
                            phi_384_ = _e205_;
                            loop {
                                let _e271_ = phi_381_;
                                let _e273_ = phi_384_;
                                local_34_ = _e271_;
                                local_35_ = _e273_;
                                let _e276_ = (_e273_ <= (_e269_ >> bitcast<u32>(1i)));
                                if _e276_ {
                                    phi_382_ = (_e271_ << bitcast<u32>(1i));
                                    phi_385_ = (_e273_ << bitcast<u32>(1i));
                                } else {
                                    phi_382_ = u32();
                                    phi_385_ = u32();
                                }
                                let _e282_ = phi_382_;
                                let _e284_ = phi_385_;
                                phi_381_ = _e282_;
                                phi_384_ = _e284_;
                                if !(_e276_) {
                                    break;
                                }
                            }
                            phi_396_ = 0u;
                            let _e11211_ = local_34_;
                            phi_399_ = _e11211_;
                            phi_401_ = _e269_;
                            let _e11215_ = local_35_;
                            phi_403_ = _e11215_;
                            loop {
                                let _e287_ = phi_396_;
                                let _e289_ = phi_399_;
                                let _e291_ = phi_401_;
                                let _e293_ = phi_403_;
                                local_23_ = _e287_;
                                let _e294_ = (_e289_ > 0u);
                                if _e294_ {
                                    if (_e291_ >= _e293_) {
                                        phi_417_ = (_e287_ | _e289_);
                                        phi_418_ = (_e291_ - _e293_);
                                    } else {
                                        phi_417_ = _e287_;
                                        phi_418_ = _e291_;
                                    }
                                    let _e299_ = phi_417_;
                                    let _e301_ = phi_418_;
                                    phi_397_ = _e299_;
                                    phi_400_ = (_e289_ >> bitcast<u32>(1i));
                                    phi_402_ = _e301_;
                                    phi_404_ = (_e293_ >> bitcast<u32>(1i));
                                } else {
                                    phi_397_ = u32();
                                    phi_400_ = u32();
                                    phi_402_ = u32();
                                    phi_404_ = u32();
                                }
                                let _e307_ = phi_397_;
                                let _e309_ = phi_400_;
                                let _e311_ = phi_402_;
                                let _e313_ = phi_404_;
                                phi_396_ = _e307_;
                                phi_399_ = _e309_;
                                phi_401_ = _e311_;
                                phi_403_ = _e313_;
                                if !(_e294_) {
                                    break;
                                }
                            }
                            let _e316_ = local_23_;
                            phi_422_ = (_e316_ + 1u);
                        }
                        let _e319_ = phi_422_;
                        phi_423_ = _e319_;
                    }
                    let _e321_ = phi_423_;
                    let _e323_ = (_e262_ + (_e185_.y * _e321_));
                    let _e325_ = select(_e323_, _e257_, (_e257_ < _e323_));
                    let _e326_ = (_e325_ + _e321_);
                    phi_437_ = _e325_;
                    phi_438_ = select(_e326_, _e257_, (_e257_ < _e326_));
                }
                let _e330_ = phi_437_;
                let _e332_ = phi_438_;
                let _e333_ = (_e232_ * 28u);
                let _e334_ = (_e333_ < _e191_);
                if _e334_ {
                    if _e334_ {
                    } else {
                        break;
                    }
                    let _e337_ = quad_params.member[_e333_];
                    phi_452_ = _e337_;
                } else {
                    phi_452_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e339_ = phi_452_;
                let _e340_ = (_e333_ + 1u);
                let _e341_ = (_e340_ < _e191_);
                if _e341_ {
                    if _e341_ {
                    } else {
                        break;
                    }
                    let _e344_ = quad_params.member[_e340_];
                    phi_465_ = _e344_;
                } else {
                    phi_465_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e346_ = phi_465_;
                let _e347_ = (_e333_ + 2u);
                let _e348_ = (_e347_ < _e191_);
                if _e348_ {
                    if _e348_ {
                    } else {
                        break;
                    }
                    let _e351_ = quad_params.member[_e347_];
                    phi_478_ = _e351_;
                } else {
                    phi_478_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e353_ = phi_478_;
                let _e354_ = (_e333_ + 3u);
                let _e355_ = (_e354_ < _e191_);
                if _e355_ {
                    if _e355_ {
                    } else {
                        break;
                    }
                    let _e358_ = quad_params.member[_e354_];
                    phi_491_ = _e358_;
                } else {
                    phi_491_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e360_ = phi_491_;
                let _e361_ = (_e333_ + 4u);
                let _e362_ = (_e361_ < _e191_);
                if _e362_ {
                    if _e362_ {
                    } else {
                        break;
                    }
                    let _e365_ = quad_params.member[_e361_];
                    phi_504_ = _e365_;
                } else {
                    phi_504_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e367_ = phi_504_;
                let _e368_ = (_e333_ + 5u);
                let _e369_ = (_e368_ < _e191_);
                if _e369_ {
                    if _e369_ {
                    } else {
                        break;
                    }
                    let _e372_ = quad_params.member[_e368_];
                    phi_517_ = _e372_;
                } else {
                    phi_517_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e374_ = phi_517_;
                let _e375_ = (_e333_ + 6u);
                let _e376_ = (_e375_ < _e191_);
                if _e376_ {
                    if _e376_ {
                    } else {
                        break;
                    }
                    let _e379_ = quad_params.member[_e375_];
                    phi_530_ = _e379_;
                } else {
                    phi_530_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e381_ = phi_530_;
                let _e382_ = (_e333_ + 7u);
                let _e383_ = (_e382_ < _e191_);
                if _e383_ {
                    if _e383_ {
                    } else {
                        break;
                    }
                    let _e386_ = quad_params.member[_e382_];
                    phi_543_ = _e386_;
                } else {
                    phi_543_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e388_ = phi_543_;
                let _e389_ = (_e333_ + 8u);
                let _e390_ = (_e389_ < _e191_);
                if _e390_ {
                    if _e390_ {
                    } else {
                        break;
                    }
                    let _e393_ = quad_params.member[_e389_];
                    phi_556_ = _e393_;
                } else {
                    phi_556_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e395_ = phi_556_;
                let _e396_ = (_e333_ + 9u);
                let _e397_ = (_e396_ < _e191_);
                if _e397_ {
                    if _e397_ {
                    } else {
                        break;
                    }
                    let _e400_ = quad_params.member[_e396_];
                    phi_569_ = _e400_;
                } else {
                    phi_569_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e402_ = phi_569_;
                let _e403_ = (_e333_ + 10u);
                let _e404_ = (_e403_ < _e191_);
                if _e404_ {
                    if _e404_ {
                    } else {
                        break;
                    }
                    let _e407_ = quad_params.member[_e403_];
                    phi_582_ = _e407_;
                } else {
                    phi_582_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e409_ = phi_582_;
                let _e410_ = (_e333_ + 11u);
                let _e411_ = (_e410_ < _e191_);
                if _e411_ {
                    if _e411_ {
                    } else {
                        break;
                    }
                    let _e414_ = quad_params.member[_e410_];
                    phi_595_ = _e414_;
                } else {
                    phi_595_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e416_ = phi_595_;
                let _e417_ = (_e333_ + 12u);
                let _e418_ = (_e417_ < _e191_);
                if _e418_ {
                    if _e418_ {
                    } else {
                        break;
                    }
                    let _e421_ = quad_params.member[_e417_];
                    phi_608_ = _e421_;
                } else {
                    phi_608_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e423_ = phi_608_;
                let _e424_ = (_e333_ + 13u);
                let _e425_ = (_e424_ < _e191_);
                if _e425_ {
                    if _e425_ {
                    } else {
                        break;
                    }
                    let _e428_ = quad_params.member[_e424_];
                    phi_621_ = _e428_;
                } else {
                    phi_621_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e430_ = phi_621_;
                let _e431_ = (_e333_ + 14u);
                let _e432_ = (_e431_ < _e191_);
                if _e432_ {
                    if _e432_ {
                    } else {
                        break;
                    }
                    let _e435_ = quad_params.member[_e431_];
                    phi_634_ = _e435_;
                } else {
                    phi_634_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e437_ = phi_634_;
                let _e438_ = (_e333_ + 15u);
                let _e439_ = (_e438_ < _e191_);
                if _e439_ {
                    if _e439_ {
                    } else {
                        break;
                    }
                    let _e442_ = quad_params.member[_e438_];
                    phi_647_ = _e442_;
                } else {
                    phi_647_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e444_ = phi_647_;
                let _e445_ = (_e333_ + 16u);
                let _e446_ = (_e445_ < _e191_);
                if _e446_ {
                    if _e446_ {
                    } else {
                        break;
                    }
                    let _e449_ = quad_params.member[_e445_];
                    phi_660_ = _e449_;
                } else {
                    phi_660_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e451_ = phi_660_;
                let _e452_ = (_e333_ + 17u);
                let _e453_ = (_e452_ < _e191_);
                if _e453_ {
                    if _e453_ {
                    } else {
                        break;
                    }
                    let _e456_ = quad_params.member[_e452_];
                    phi_673_ = _e456_;
                } else {
                    phi_673_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e458_ = phi_673_;
                let _e459_ = (_e333_ + 18u);
                let _e460_ = (_e459_ < _e191_);
                if _e460_ {
                    if _e460_ {
                    } else {
                        break;
                    }
                    let _e463_ = quad_params.member[_e459_];
                    phi_686_ = _e463_;
                } else {
                    phi_686_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e465_ = phi_686_;
                let _e466_ = (_e333_ + 19u);
                let _e467_ = (_e466_ < _e191_);
                if _e467_ {
                    if _e467_ {
                    } else {
                        break;
                    }
                    let _e470_ = quad_params.member[_e466_];
                    phi_699_ = _e470_;
                } else {
                    phi_699_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e472_ = phi_699_;
                let _e473_ = (_e333_ + 20u);
                let _e474_ = (_e473_ < _e191_);
                if _e474_ {
                    if _e474_ {
                    } else {
                        break;
                    }
                    let _e477_ = quad_params.member[_e473_];
                    phi_712_ = _e477_;
                } else {
                    phi_712_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e479_ = phi_712_;
                let _e480_ = (_e333_ + 21u);
                let _e481_ = (_e480_ < _e191_);
                if _e481_ {
                    if _e481_ {
                    } else {
                        break;
                    }
                    let _e484_ = quad_params.member[_e480_];
                    phi_725_ = _e484_;
                } else {
                    phi_725_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e486_ = phi_725_;
                let _e487_ = (_e333_ + 22u);
                let _e488_ = (_e487_ < _e191_);
                if _e488_ {
                    if _e488_ {
                    } else {
                        break;
                    }
                    let _e491_ = quad_params.member[_e487_];
                    phi_738_ = _e491_;
                } else {
                    phi_738_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e493_ = phi_738_;
                let _e494_ = (_e333_ + 23u);
                let _e495_ = (_e494_ < _e191_);
                if _e495_ {
                    if _e495_ {
                    } else {
                        break;
                    }
                    let _e498_ = quad_params.member[_e494_];
                    phi_751_ = _e498_;
                } else {
                    phi_751_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e500_ = phi_751_;
                let _e501_ = (_e333_ + 24u);
                let _e502_ = (_e501_ < _e191_);
                if _e502_ {
                    if _e502_ {
                    } else {
                        break;
                    }
                    let _e505_ = quad_params.member[_e501_];
                    phi_764_ = _e505_;
                } else {
                    phi_764_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e507_ = phi_764_;
                let _e508_ = (_e333_ + 25u);
                let _e509_ = (_e508_ < _e191_);
                if _e509_ {
                    if _e509_ {
                    } else {
                        break;
                    }
                    let _e512_ = quad_params.member[_e508_];
                    phi_777_ = _e512_;
                } else {
                    phi_777_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e514_ = phi_777_;
                let _e515_ = (_e333_ + 26u);
                let _e516_ = (_e515_ < _e191_);
                if _e516_ {
                    if _e516_ {
                    } else {
                        break;
                    }
                    let _e519_ = quad_params.member[_e515_];
                    phi_790_ = _e519_;
                } else {
                    phi_790_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e521_ = phi_790_;
                let _e522_ = (_e333_ + 27u);
                let _e523_ = (_e522_ < _e191_);
                if _e523_ {
                    if _e523_ {
                    } else {
                        break;
                    }
                    let _e526_ = quad_params.member[_e522_];
                    phi_803_ = _e526_;
                } else {
                    phi_803_ = vec4<f32>(0f, 0f, 0f, 0f);
                }
                let _e528_ = phi_803_;
                let _e530_ = bitcast<u32>(_e430_.x);
                let _e531_ = (_e530_ & 2139095040u);
                if (_e531_ != 2139095040u) {
                    if (_e430_.x <= 0f) {
                        phi_837_ = 0f;
                    } else {
                        if (_e430_.x >= 1f) {
                            phi_836_ = 1f;
                        } else {
                            if (_e531_ == 2139095040u) {
                                phi_830_ = true;
                            } else {
                                phi_830_ = (_e531_ == 0u);
                            }
                            let _e540_ = phi_830_;
                            phi_836_ = bitcast<f32>(select(_e530_, 0u, _e540_));
                        }
                        let _e544_ = phi_836_;
                        phi_837_ = _e544_;
                    }
                    let _e546_ = phi_837_;
                    phi_844_ = _e546_;
                } else {
                    phi_844_ = select(0f, 1f, (_e530_ == 2139095040u));
                }
                let _e548_ = phi_844_;
                let _e550_ = bitcast<u32>(_e430_.y);
                let _e551_ = (_e550_ & 2139095040u);
                if (_e551_ != 2139095040u) {
                    if (_e430_.y <= 0f) {
                        phi_877_ = 0f;
                    } else {
                        if (_e430_.y >= 1f) {
                            phi_876_ = 1f;
                        } else {
                            if (_e551_ == 2139095040u) {
                                phi_870_ = true;
                            } else {
                                phi_870_ = (_e551_ == 0u);
                            }
                            let _e560_ = phi_870_;
                            phi_876_ = bitcast<f32>(select(_e550_, 0u, _e560_));
                        }
                        let _e564_ = phi_876_;
                        phi_877_ = _e564_;
                    }
                    let _e566_ = phi_877_;
                    phi_884_ = _e566_;
                } else {
                    phi_884_ = select(0f, 1f, (_e550_ == 2139095040u));
                }
                let _e568_ = phi_884_;
                let _e570_ = bitcast<u32>(_e430_.z);
                let _e571_ = (_e570_ & 2139095040u);
                if (_e571_ != 2139095040u) {
                    if (_e430_.z <= 0f) {
                        phi_917_ = 0f;
                    } else {
                        if (_e430_.z >= 1f) {
                            phi_916_ = 1f;
                        } else {
                            if (_e571_ == 2139095040u) {
                                phi_910_ = true;
                            } else {
                                phi_910_ = (_e571_ == 0u);
                            }
                            let _e580_ = phi_910_;
                            phi_916_ = bitcast<f32>(select(_e570_, 0u, _e580_));
                        }
                        let _e584_ = phi_916_;
                        phi_917_ = _e584_;
                    }
                    let _e586_ = phi_917_;
                    phi_924_ = _e586_;
                } else {
                    phi_924_ = select(0f, 1f, (_e570_ == 2139095040u));
                }
                let _e588_ = phi_924_;
                let _e590_ = bitcast<u32>(_e430_.w);
                let _e591_ = (_e590_ & 2139095040u);
                if (_e591_ != 2139095040u) {
                    if (_e430_.w <= 0f) {
                        phi_957_ = 0f;
                    } else {
                        if (_e430_.w >= 1f) {
                            phi_956_ = 1f;
                        } else {
                            if (_e591_ == 2139095040u) {
                                phi_950_ = true;
                            } else {
                                phi_950_ = (_e591_ == 0u);
                            }
                            let _e600_ = phi_950_;
                            phi_956_ = bitcast<f32>(select(_e590_, 0u, _e600_));
                        }
                        let _e604_ = phi_956_;
                        phi_957_ = _e604_;
                    }
                    let _e606_ = phi_957_;
                    phi_964_ = _e606_;
                } else {
                    phi_964_ = select(0f, 1f, (_e590_ == 2139095040u));
                }
                let _e608_ = phi_964_;
                let _e630_ = bitcast<u32>(_e493_.x);
                let _e631_ = (_e630_ & 2139095040u);
                if (_e631_ != 2139095040u) {
                    if (_e493_.x <= -32f) {
                        phi_1050_ = -32f;
                    } else {
                        if (_e493_.x >= 32f) {
                            phi_1049_ = 32f;
                        } else {
                            if (_e631_ == 2139095040u) {
                                phi_1043_ = true;
                            } else {
                                phi_1043_ = (_e631_ == 0u);
                            }
                            let _e638_ = phi_1043_;
                            phi_1049_ = bitcast<f32>(select(_e630_, 0u, _e638_));
                        }
                        let _e642_ = phi_1049_;
                        phi_1050_ = _e642_;
                    }
                    let _e644_ = phi_1050_;
                    phi_1051_ = _e644_;
                } else {
                    phi_1051_ = 0f;
                }
                let _e646_ = phi_1051_;
                let _e648_ = bitcast<u32>(_e493_.y);
                let _e649_ = (_e648_ & 2139095040u);
                if (_e649_ != 2139095040u) {
                    if (_e493_.y <= -32f) {
                        phi_1116_ = -32f;
                    } else {
                        if (_e493_.y >= 32f) {
                            phi_1115_ = 32f;
                        } else {
                            if (_e649_ == 2139095040u) {
                                phi_1109_ = true;
                            } else {
                                phi_1109_ = (_e649_ == 0u);
                            }
                            let _e656_ = phi_1109_;
                            phi_1115_ = bitcast<f32>(select(_e648_, 0u, _e656_));
                        }
                        let _e660_ = phi_1115_;
                        phi_1116_ = _e660_;
                    }
                    let _e662_ = phi_1116_;
                    phi_1117_ = _e662_;
                } else {
                    phi_1117_ = 0f;
                }
                let _e664_ = phi_1117_;
                let _e666_ = bitcast<u32>(_e493_.z);
                let _e667_ = (_e666_ & 2139095040u);
                if (_e667_ != 2139095040u) {
                    if (_e493_.z <= -32f) {
                        phi_1182_ = -32f;
                    } else {
                        if (_e493_.z >= 32f) {
                            phi_1181_ = 32f;
                        } else {
                            if (_e667_ == 2139095040u) {
                                phi_1175_ = true;
                            } else {
                                phi_1175_ = (_e667_ == 0u);
                            }
                            let _e674_ = phi_1175_;
                            phi_1181_ = bitcast<f32>(select(_e666_, 0u, _e674_));
                        }
                        let _e678_ = phi_1181_;
                        phi_1182_ = _e678_;
                    }
                    let _e680_ = phi_1182_;
                    phi_1183_ = _e680_;
                } else {
                    phi_1183_ = 0f;
                }
                let _e682_ = phi_1183_;
                let _e684_ = bitcast<u32>(_e493_.w);
                let _e685_ = (_e684_ & 2139095040u);
                if (_e685_ != 2139095040u) {
                    if (_e493_.w <= -32f) {
                        phi_1248_ = -32f;
                    } else {
                        if (_e493_.w >= 32f) {
                            phi_1247_ = 32f;
                        } else {
                            if (_e685_ == 2139095040u) {
                                phi_1241_ = true;
                            } else {
                                phi_1241_ = (_e685_ == 0u);
                            }
                            let _e692_ = phi_1241_;
                            phi_1247_ = bitcast<f32>(select(_e684_, 0u, _e692_));
                        }
                        let _e696_ = phi_1247_;
                        phi_1248_ = _e696_;
                    }
                    let _e698_ = phi_1248_;
                    phi_1249_ = _e698_;
                } else {
                    phi_1249_ = 0f;
                }
                let _e700_ = phi_1249_;
                let _e702_ = bitcast<u32>(_e500_.x);
                let _e703_ = (_e702_ & 2139095040u);
                if (_e703_ != 2139095040u) {
                    if (_e500_.x <= -16f) {
                        phi_1315_ = -16f;
                    } else {
                        if (_e500_.x >= 16f) {
                            phi_1314_ = 16f;
                        } else {
                            if (_e703_ == 2139095040u) {
                                phi_1308_ = true;
                            } else {
                                phi_1308_ = (_e703_ == 0u);
                            }
                            let _e710_ = phi_1308_;
                            phi_1314_ = bitcast<f32>(select(_e702_, 0u, _e710_));
                        }
                        let _e714_ = phi_1314_;
                        phi_1315_ = _e714_;
                    }
                    let _e716_ = phi_1315_;
                    phi_1316_ = _e716_;
                } else {
                    phi_1316_ = 0f;
                }
                let _e718_ = phi_1316_;
                let _e720_ = bitcast<u32>(_e500_.y);
                let _e721_ = (_e720_ & 2139095040u);
                if (_e721_ != 2139095040u) {
                    if (_e500_.y <= -16f) {
                        phi_1381_ = -16f;
                    } else {
                        if (_e500_.y >= 16f) {
                            phi_1380_ = 16f;
                        } else {
                            if (_e721_ == 2139095040u) {
                                phi_1374_ = true;
                            } else {
                                phi_1374_ = (_e721_ == 0u);
                            }
                            let _e728_ = phi_1374_;
                            phi_1380_ = bitcast<f32>(select(_e720_, 0u, _e728_));
                        }
                        let _e732_ = phi_1380_;
                        phi_1381_ = _e732_;
                    }
                    let _e734_ = phi_1381_;
                    phi_1382_ = _e734_;
                } else {
                    phi_1382_ = 0f;
                }
                let _e736_ = phi_1382_;
                let _e738_ = bitcast<u32>(_e500_.z);
                let _e739_ = (_e738_ & 2139095040u);
                if (_e739_ != 2139095040u) {
                    if (_e500_.z <= -16f) {
                        phi_1447_ = -16f;
                    } else {
                        if (_e500_.z >= 16f) {
                            phi_1446_ = 16f;
                        } else {
                            if (_e739_ == 2139095040u) {
                                phi_1440_ = true;
                            } else {
                                phi_1440_ = (_e739_ == 0u);
                            }
                            let _e746_ = phi_1440_;
                            phi_1446_ = bitcast<f32>(select(_e738_, 0u, _e746_));
                        }
                        let _e750_ = phi_1446_;
                        phi_1447_ = _e750_;
                    }
                    let _e752_ = phi_1447_;
                    phi_1448_ = _e752_;
                } else {
                    phi_1448_ = 0f;
                }
                let _e754_ = phi_1448_;
                let _e756_ = bitcast<u32>(_e500_.w);
                let _e757_ = (_e756_ & 2139095040u);
                if (_e757_ != 2139095040u) {
                    if (_e500_.w <= -16f) {
                        phi_1513_ = -16f;
                    } else {
                        if (_e500_.w >= 16f) {
                            phi_1512_ = 16f;
                        } else {
                            if (_e757_ == 2139095040u) {
                                phi_1506_ = true;
                            } else {
                                phi_1506_ = (_e757_ == 0u);
                            }
                            let _e764_ = phi_1506_;
                            phi_1512_ = bitcast<f32>(select(_e756_, 0u, _e764_));
                        }
                        let _e768_ = phi_1512_;
                        phi_1513_ = _e768_;
                    }
                    let _e770_ = phi_1513_;
                    phi_1514_ = _e770_;
                } else {
                    phi_1514_ = 0f;
                }
                let _e772_ = phi_1514_;
                let _e774_ = bitcast<u32>(_e507_.x);
                let _e775_ = (_e774_ & 2139095040u);
                if (_e775_ != 2139095040u) {
                    if (_e507_.x <= 0f) {
                        phi_1579_ = 0f;
                    } else {
                        if (_e507_.x >= 1f) {
                            phi_1578_ = 1f;
                        } else {
                            if (_e775_ == 2139095040u) {
                                phi_1572_ = true;
                            } else {
                                phi_1572_ = (_e775_ == 0u);
                            }
                            let _e782_ = phi_1572_;
                            phi_1578_ = bitcast<f32>(select(_e774_, 0u, _e782_));
                        }
                        let _e786_ = phi_1578_;
                        phi_1579_ = _e786_;
                    }
                    let _e788_ = phi_1579_;
                    phi_1580_ = _e788_;
                } else {
                    phi_1580_ = 0f;
                }
                let _e790_ = phi_1580_;
                let _e792_ = bitcast<u32>(_e507_.y);
                let _e793_ = (_e792_ & 2139095040u);
                if (_e793_ != 2139095040u) {
                    if (_e507_.y <= 0f) {
                        phi_1645_ = 0f;
                    } else {
                        if (_e507_.y >= 1f) {
                            phi_1644_ = 1f;
                        } else {
                            if (_e793_ == 2139095040u) {
                                phi_1638_ = true;
                            } else {
                                phi_1638_ = (_e793_ == 0u);
                            }
                            let _e800_ = phi_1638_;
                            phi_1644_ = bitcast<f32>(select(_e792_, 0u, _e800_));
                        }
                        let _e804_ = phi_1644_;
                        phi_1645_ = _e804_;
                    }
                    let _e806_ = phi_1645_;
                    phi_1646_ = _e806_;
                } else {
                    phi_1646_ = 0f;
                }
                let _e808_ = phi_1646_;
                let _e810_ = bitcast<u32>(_e507_.z);
                let _e811_ = (_e810_ & 2139095040u);
                if (_e811_ != 2139095040u) {
                    if (_e507_.z <= 0f) {
                        phi_1711_ = 0f;
                    } else {
                        if (_e507_.z >= 1f) {
                            phi_1710_ = 1f;
                        } else {
                            if (_e811_ == 2139095040u) {
                                phi_1704_ = true;
                            } else {
                                phi_1704_ = (_e811_ == 0u);
                            }
                            let _e818_ = phi_1704_;
                            phi_1710_ = bitcast<f32>(select(_e810_, 0u, _e818_));
                        }
                        let _e822_ = phi_1710_;
                        phi_1711_ = _e822_;
                    }
                    let _e824_ = phi_1711_;
                    phi_1712_ = _e824_;
                } else {
                    phi_1712_ = 0f;
                }
                let _e826_ = phi_1712_;
                let _e828_ = bitcast<u32>(_e507_.w);
                let _e829_ = (_e828_ & 2139095040u);
                if (_e829_ != 2139095040u) {
                    if (_e507_.w <= 0f) {
                        phi_1777_ = 0f;
                    } else {
                        if (_e507_.w >= 1f) {
                            phi_1776_ = 1f;
                        } else {
                            if (_e829_ == 2139095040u) {
                                phi_1770_ = true;
                            } else {
                                phi_1770_ = (_e829_ == 0u);
                            }
                            let _e836_ = phi_1770_;
                            phi_1776_ = bitcast<f32>(select(_e828_, 0u, _e836_));
                        }
                        let _e840_ = phi_1776_;
                        phi_1777_ = _e840_;
                    }
                    let _e842_ = phi_1777_;
                    phi_1778_ = _e842_;
                } else {
                    phi_1778_ = 0f;
                }
                let _e844_ = phi_1778_;
                let _e846_ = bitcast<u32>(_e514_.x);
                let _e847_ = (_e846_ & 2139095040u);
                if (_e847_ != 2139095040u) {
                    if (_e514_.x <= 0f) {
                        phi_1843_ = 0f;
                    } else {
                        if (_e514_.x >= 1f) {
                            phi_1842_ = 1f;
                        } else {
                            if (_e847_ == 2139095040u) {
                                phi_1836_ = true;
                            } else {
                                phi_1836_ = (_e847_ == 0u);
                            }
                            let _e854_ = phi_1836_;
                            phi_1842_ = bitcast<f32>(select(_e846_, 0u, _e854_));
                        }
                        let _e858_ = phi_1842_;
                        phi_1843_ = _e858_;
                    }
                    let _e860_ = phi_1843_;
                    phi_1844_ = _e860_;
                } else {
                    phi_1844_ = 0f;
                }
                let _e862_ = phi_1844_;
                let _e864_ = bitcast<u32>(_e514_.y);
                let _e865_ = (_e864_ & 2139095040u);
                if (_e865_ != 2139095040u) {
                    if (_e514_.y <= 0f) {
                        phi_1909_ = 0f;
                    } else {
                        if (_e514_.y >= 1f) {
                            phi_1908_ = 1f;
                        } else {
                            if (_e865_ == 2139095040u) {
                                phi_1902_ = true;
                            } else {
                                phi_1902_ = (_e865_ == 0u);
                            }
                            let _e872_ = phi_1902_;
                            phi_1908_ = bitcast<f32>(select(_e864_, 0u, _e872_));
                        }
                        let _e876_ = phi_1908_;
                        phi_1909_ = _e876_;
                    }
                    let _e878_ = phi_1909_;
                    phi_1910_ = _e878_;
                } else {
                    phi_1910_ = 0f;
                }
                let _e880_ = phi_1910_;
                let _e882_ = bitcast<u32>(_e514_.z);
                let _e883_ = (_e882_ & 2139095040u);
                if (_e883_ != 2139095040u) {
                    if (_e514_.z <= 0f) {
                        phi_1975_ = 0f;
                    } else {
                        if (_e514_.z >= 1f) {
                            phi_1974_ = 1f;
                        } else {
                            if (_e883_ == 2139095040u) {
                                phi_1968_ = true;
                            } else {
                                phi_1968_ = (_e883_ == 0u);
                            }
                            let _e890_ = phi_1968_;
                            phi_1974_ = bitcast<f32>(select(_e882_, 0u, _e890_));
                        }
                        let _e894_ = phi_1974_;
                        phi_1975_ = _e894_;
                    }
                    let _e896_ = phi_1975_;
                    phi_1976_ = _e896_;
                } else {
                    phi_1976_ = 0f;
                }
                let _e898_ = phi_1976_;
                let _e900_ = bitcast<u32>(_e514_.w);
                let _e901_ = (_e900_ & 2139095040u);
                if (_e901_ != 2139095040u) {
                    if (_e514_.w <= 0f) {
                        phi_2041_ = 0f;
                    } else {
                        if (_e514_.w >= 1f) {
                            phi_2040_ = 1f;
                        } else {
                            if (_e901_ == 2139095040u) {
                                phi_2034_ = true;
                            } else {
                                phi_2034_ = (_e901_ == 0u);
                            }
                            let _e908_ = phi_2034_;
                            phi_2040_ = bitcast<f32>(select(_e900_, 0u, _e908_));
                        }
                        let _e912_ = phi_2040_;
                        phi_2041_ = _e912_;
                    }
                    let _e914_ = phi_2041_;
                    phi_2042_ = _e914_;
                } else {
                    phi_2042_ = 0f;
                }
                let _e916_ = phi_2042_;
                let _e918_ = bitcast<u32>(_e521_.x);
                let _e919_ = (_e918_ & 2139095040u);
                if (_e919_ != 2139095040u) {
                    if (_e521_.x <= -4f) {
                        phi_2108_ = -4f;
                    } else {
                        if (_e521_.x >= 4f) {
                            phi_2107_ = 4f;
                        } else {
                            if (_e919_ == 2139095040u) {
                                phi_2101_ = true;
                            } else {
                                phi_2101_ = (_e919_ == 0u);
                            }
                            let _e926_ = phi_2101_;
                            phi_2107_ = bitcast<f32>(select(_e918_, 0u, _e926_));
                        }
                        let _e930_ = phi_2107_;
                        phi_2108_ = _e930_;
                    }
                    let _e932_ = phi_2108_;
                    phi_2109_ = _e932_;
                } else {
                    phi_2109_ = 0f;
                }
                let _e934_ = phi_2109_;
                let _e936_ = bitcast<u32>(_e521_.y);
                let _e937_ = (_e936_ & 2139095040u);
                if (_e937_ != 2139095040u) {
                    if (_e521_.y <= -4f) {
                        phi_2174_ = -4f;
                    } else {
                        if (_e521_.y >= 4f) {
                            phi_2173_ = 4f;
                        } else {
                            if (_e937_ == 2139095040u) {
                                phi_2167_ = true;
                            } else {
                                phi_2167_ = (_e937_ == 0u);
                            }
                            let _e944_ = phi_2167_;
                            phi_2173_ = bitcast<f32>(select(_e936_, 0u, _e944_));
                        }
                        let _e948_ = phi_2173_;
                        phi_2174_ = _e948_;
                    }
                    let _e950_ = phi_2174_;
                    phi_2175_ = _e950_;
                } else {
                    phi_2175_ = 0f;
                }
                let _e952_ = phi_2175_;
                let _e954_ = bitcast<u32>(_e521_.z);
                let _e955_ = (_e954_ & 2139095040u);
                if (_e955_ != 2139095040u) {
                    if (_e521_.z <= -4f) {
                        phi_2240_ = -4f;
                    } else {
                        if (_e521_.z >= 4f) {
                            phi_2239_ = 4f;
                        } else {
                            if (_e955_ == 2139095040u) {
                                phi_2233_ = true;
                            } else {
                                phi_2233_ = (_e955_ == 0u);
                            }
                            let _e962_ = phi_2233_;
                            phi_2239_ = bitcast<f32>(select(_e954_, 0u, _e962_));
                        }
                        let _e966_ = phi_2239_;
                        phi_2240_ = _e966_;
                    }
                    let _e968_ = phi_2240_;
                    phi_2241_ = _e968_;
                } else {
                    phi_2241_ = 0f;
                }
                let _e970_ = phi_2241_;
                let _e972_ = bitcast<u32>(_e521_.w);
                let _e973_ = (_e972_ & 2139095040u);
                if (_e973_ != 2139095040u) {
                    if (_e521_.w <= -4f) {
                        phi_2306_ = -4f;
                    } else {
                        if (_e521_.w >= 4f) {
                            phi_2305_ = 4f;
                        } else {
                            if (_e973_ == 2139095040u) {
                                phi_2299_ = true;
                            } else {
                                phi_2299_ = (_e973_ == 0u);
                            }
                            let _e980_ = phi_2299_;
                            phi_2305_ = bitcast<f32>(select(_e972_, 0u, _e980_));
                        }
                        let _e984_ = phi_2305_;
                        phi_2306_ = _e984_;
                    }
                    let _e986_ = phi_2306_;
                    phi_2307_ = _e986_;
                } else {
                    phi_2307_ = 0f;
                }
                let _e988_ = phi_2307_;
                let _e990_ = bitcast<u32>(_e528_.x);
                let _e991_ = (_e990_ & 2139095040u);
                if (_e991_ != 2139095040u) {
                    if (_e528_.x <= -4f) {
                        phi_2373_ = -4f;
                    } else {
                        if (_e528_.x >= 4f) {
                            phi_2372_ = 4f;
                        } else {
                            if (_e991_ == 2139095040u) {
                                phi_2366_ = true;
                            } else {
                                phi_2366_ = (_e991_ == 0u);
                            }
                            let _e998_ = phi_2366_;
                            phi_2372_ = bitcast<f32>(select(_e990_, 0u, _e998_));
                        }
                        let _e1002_ = phi_2372_;
                        phi_2373_ = _e1002_;
                    }
                    let _e1004_ = phi_2373_;
                    phi_2374_ = _e1004_;
                } else {
                    phi_2374_ = 0f;
                }
                let _e1006_ = phi_2374_;
                let _e1008_ = bitcast<u32>(_e528_.y);
                let _e1009_ = (_e1008_ & 2139095040u);
                if (_e1009_ != 2139095040u) {
                    if (_e528_.y <= -4f) {
                        phi_2439_ = -4f;
                    } else {
                        if (_e528_.y >= 4f) {
                            phi_2438_ = 4f;
                        } else {
                            if (_e1009_ == 2139095040u) {
                                phi_2432_ = true;
                            } else {
                                phi_2432_ = (_e1009_ == 0u);
                            }
                            let _e1016_ = phi_2432_;
                            phi_2438_ = bitcast<f32>(select(_e1008_, 0u, _e1016_));
                        }
                        let _e1020_ = phi_2438_;
                        phi_2439_ = _e1020_;
                    }
                    let _e1022_ = phi_2439_;
                    phi_2440_ = _e1022_;
                } else {
                    phi_2440_ = 0f;
                }
                let _e1024_ = phi_2440_;
                let _e1026_ = bitcast<u32>(_e528_.z);
                let _e1027_ = (_e1026_ & 2139095040u);
                if (_e1027_ != 2139095040u) {
                    if (_e528_.z <= -4f) {
                        phi_2505_ = -4f;
                    } else {
                        if (_e528_.z >= 4f) {
                            phi_2504_ = 4f;
                        } else {
                            if (_e1027_ == 2139095040u) {
                                phi_2498_ = true;
                            } else {
                                phi_2498_ = (_e1027_ == 0u);
                            }
                            let _e1034_ = phi_2498_;
                            phi_2504_ = bitcast<f32>(select(_e1026_, 0u, _e1034_));
                        }
                        let _e1038_ = phi_2504_;
                        phi_2505_ = _e1038_;
                    }
                    let _e1040_ = phi_2505_;
                    phi_2506_ = _e1040_;
                } else {
                    phi_2506_ = 0f;
                }
                let _e1042_ = phi_2506_;
                let _e1044_ = bitcast<u32>(_e528_.w);
                let _e1045_ = (_e1044_ & 2139095040u);
                if (_e1045_ != 2139095040u) {
                    if (_e528_.w <= -4f) {
                        phi_2571_ = -4f;
                    } else {
                        if (_e528_.w >= 4f) {
                            phi_2570_ = 4f;
                        } else {
                            if (_e1045_ == 2139095040u) {
                                phi_2564_ = true;
                            } else {
                                phi_2564_ = (_e1045_ == 0u);
                            }
                            let _e1052_ = phi_2564_;
                            phi_2570_ = bitcast<f32>(select(_e1044_, 0u, _e1052_));
                        }
                        let _e1056_ = phi_2570_;
                        phi_2571_ = _e1056_;
                    }
                    let _e1058_ = phi_2571_;
                    phi_2572_ = _e1058_;
                } else {
                    phi_2572_ = 0f;
                }
                let _e1060_ = phi_2572_;
                let _e1061_ = (1f - _e790_);
                let _e1062_ = (1f - _e808_);
                let _e1063_ = (1f - _e826_);
                let _e1064_ = (1f - _e844_);
                if _e263_ {
                    let _e1065_ = (_e262_ > 0u);
                    if _e1065_ {
                        let _e1066_ = (_e262_ < _e255_);
                        let _e1067_ = (_e196_ == 0u);
                        if _e1067_ {
                            if _e1066_ {
                                let _e1070_ = (((_e232_ * _e255_) + _e262_) * 12u);
                                let _e1071_ = (_e1070_ < _e193_);
                                if _e1071_ {
                                    if _e1071_ {
                                    } else {
                                        break;
                                    }
                                    let _e1074_ = tile_checkpoints.member[_e1070_];
                                    phi_2607_ = _e1074_;
                                } else {
                                    phi_2607_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e1076_ = phi_2607_;
                                let _e1078_ = bitcast<u32>(_e1076_.x);
                                let _e1079_ = (_e1078_ & 2139095040u);
                                if (_e1079_ == 2139095040u) {
                                    phi_2619_ = true;
                                } else {
                                    phi_2619_ = (_e1079_ == 0u);
                                }
                                let _e1083_ = phi_2619_;
                                let _e1087_ = bitcast<u32>(_e1076_.y);
                                let _e1088_ = (_e1087_ & 2139095040u);
                                if (_e1088_ == 2139095040u) {
                                    phi_2636_ = true;
                                } else {
                                    phi_2636_ = (_e1088_ == 0u);
                                }
                                let _e1092_ = phi_2636_;
                                let _e1096_ = bitcast<u32>(_e1076_.z);
                                let _e1097_ = (_e1096_ & 2139095040u);
                                if (_e1097_ == 2139095040u) {
                                    phi_2653_ = true;
                                } else {
                                    phi_2653_ = (_e1097_ == 0u);
                                }
                                let _e1101_ = phi_2653_;
                                let _e1105_ = bitcast<u32>(_e1076_.w);
                                let _e1106_ = (_e1105_ & 2139095040u);
                                if (_e1106_ == 2139095040u) {
                                    phi_2670_ = true;
                                } else {
                                    phi_2670_ = (_e1106_ == 0u);
                                }
                                let _e1110_ = phi_2670_;
                                local = array<f32, 4>(bitcast<f32>(select(_e1078_, 0u, _e1083_)), bitcast<f32>(select(_e1087_, 0u, _e1092_)), bitcast<f32>(select(_e1096_, 0u, _e1101_)), bitcast<f32>(select(_e1105_, 0u, _e1110_)));
                                let _e1114_ = (_e1070_ + 1u);
                                let _e1115_ = (_e1114_ < _e193_);
                                if _e1115_ {
                                    if _e1115_ {
                                    } else {
                                        break;
                                    }
                                    let _e1118_ = tile_checkpoints.member[_e1114_];
                                    phi_2694_ = _e1118_;
                                } else {
                                    phi_2694_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e1120_ = phi_2694_;
                                let _e1122_ = bitcast<u32>(_e1120_.x);
                                let _e1123_ = (_e1122_ & 2139095040u);
                                if (_e1123_ == 2139095040u) {
                                    phi_2706_ = true;
                                } else {
                                    phi_2706_ = (_e1123_ == 0u);
                                }
                                let _e1127_ = phi_2706_;
                                let _e1131_ = bitcast<u32>(_e1120_.y);
                                let _e1132_ = (_e1131_ & 2139095040u);
                                if (_e1132_ == 2139095040u) {
                                    phi_2723_ = true;
                                } else {
                                    phi_2723_ = (_e1132_ == 0u);
                                }
                                let _e1136_ = phi_2723_;
                                let _e1140_ = bitcast<u32>(_e1120_.z);
                                let _e1141_ = (_e1140_ & 2139095040u);
                                if (_e1141_ == 2139095040u) {
                                    phi_2740_ = true;
                                } else {
                                    phi_2740_ = (_e1141_ == 0u);
                                }
                                let _e1145_ = phi_2740_;
                                let _e1149_ = bitcast<u32>(_e1120_.w);
                                let _e1150_ = (_e1149_ & 2139095040u);
                                if (_e1150_ == 2139095040u) {
                                    phi_2757_ = true;
                                } else {
                                    phi_2757_ = (_e1150_ == 0u);
                                }
                                let _e1154_ = phi_2757_;
                                local_1_ = array<f32, 4>(bitcast<f32>(select(_e1122_, 0u, _e1127_)), bitcast<f32>(select(_e1131_, 0u, _e1136_)), bitcast<f32>(select(_e1140_, 0u, _e1145_)), bitcast<f32>(select(_e1149_, 0u, _e1154_)));
                                let _e1158_ = (_e1070_ + 2u);
                                let _e1159_ = (_e1158_ < _e193_);
                                if _e1159_ {
                                    if _e1159_ {
                                    } else {
                                        break;
                                    }
                                    let _e1162_ = tile_checkpoints.member[_e1158_];
                                    phi_2781_ = _e1162_;
                                } else {
                                    phi_2781_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e1164_ = phi_2781_;
                                let _e1166_ = bitcast<u32>(_e1164_.x);
                                let _e1167_ = (_e1166_ & 2139095040u);
                                if (_e1167_ == 2139095040u) {
                                    phi_2793_ = true;
                                } else {
                                    phi_2793_ = (_e1167_ == 0u);
                                }
                                let _e1171_ = phi_2793_;
                                let _e1175_ = bitcast<u32>(_e1164_.y);
                                let _e1176_ = (_e1175_ & 2139095040u);
                                if (_e1176_ == 2139095040u) {
                                    phi_2810_ = true;
                                } else {
                                    phi_2810_ = (_e1176_ == 0u);
                                }
                                let _e1180_ = phi_2810_;
                                let _e1184_ = bitcast<u32>(_e1164_.z);
                                let _e1185_ = (_e1184_ & 2139095040u);
                                if (_e1185_ == 2139095040u) {
                                    phi_2827_ = true;
                                } else {
                                    phi_2827_ = (_e1185_ == 0u);
                                }
                                let _e1189_ = phi_2827_;
                                let _e1193_ = bitcast<u32>(_e1164_.w);
                                let _e1194_ = (_e1193_ & 2139095040u);
                                if (_e1194_ == 2139095040u) {
                                    phi_2844_ = true;
                                } else {
                                    phi_2844_ = (_e1194_ == 0u);
                                }
                                let _e1198_ = phi_2844_;
                                local_2_ = array<f32, 4>(bitcast<f32>(select(_e1166_, 0u, _e1171_)), bitcast<f32>(select(_e1175_, 0u, _e1180_)), bitcast<f32>(select(_e1184_, 0u, _e1189_)), bitcast<f32>(select(_e1193_, 0u, _e1198_)));
                                let _e1202_ = (_e1070_ + 3u);
                                let _e1203_ = (_e1202_ < _e193_);
                                if _e1203_ {
                                    if _e1203_ {
                                    } else {
                                        break;
                                    }
                                    let _e1206_ = tile_checkpoints.member[_e1202_];
                                    phi_2868_ = _e1206_;
                                } else {
                                    phi_2868_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e1208_ = phi_2868_;
                                let _e1210_ = bitcast<u32>(_e1208_.x);
                                let _e1211_ = (_e1210_ & 2139095040u);
                                if (_e1211_ == 2139095040u) {
                                    phi_2880_ = true;
                                } else {
                                    phi_2880_ = (_e1211_ == 0u);
                                }
                                let _e1215_ = phi_2880_;
                                let _e1219_ = bitcast<u32>(_e1208_.y);
                                let _e1220_ = (_e1219_ & 2139095040u);
                                if (_e1220_ == 2139095040u) {
                                    phi_2897_ = true;
                                } else {
                                    phi_2897_ = (_e1220_ == 0u);
                                }
                                let _e1224_ = phi_2897_;
                                let _e1228_ = bitcast<u32>(_e1208_.z);
                                let _e1229_ = (_e1228_ & 2139095040u);
                                if (_e1229_ == 2139095040u) {
                                    phi_2914_ = true;
                                } else {
                                    phi_2914_ = (_e1229_ == 0u);
                                }
                                let _e1233_ = phi_2914_;
                                let _e1237_ = bitcast<u32>(_e1208_.w);
                                let _e1238_ = (_e1237_ & 2139095040u);
                                if (_e1238_ == 2139095040u) {
                                    phi_2931_ = true;
                                } else {
                                    phi_2931_ = (_e1238_ == 0u);
                                }
                                let _e1242_ = phi_2931_;
                                local_3_ = array<f32, 4>(bitcast<f32>(select(_e1210_, 0u, _e1215_)), bitcast<f32>(select(_e1219_, 0u, _e1224_)), bitcast<f32>(select(_e1228_, 0u, _e1233_)), bitcast<f32>(select(_e1237_, 0u, _e1242_)));
                                let _e1246_ = (_e1070_ + 4u);
                                let _e1247_ = (_e1246_ < _e193_);
                                if _e1247_ {
                                    if _e1247_ {
                                    } else {
                                        break;
                                    }
                                    let _e1250_ = tile_checkpoints.member[_e1246_];
                                    phi_2955_ = _e1250_;
                                } else {
                                    phi_2955_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e1252_ = phi_2955_;
                                let _e1254_ = bitcast<u32>(_e1252_.x);
                                let _e1255_ = (_e1254_ & 2139095040u);
                                if (_e1255_ == 2139095040u) {
                                    phi_2967_ = true;
                                } else {
                                    phi_2967_ = (_e1255_ == 0u);
                                }
                                let _e1259_ = phi_2967_;
                                let _e1263_ = bitcast<u32>(_e1252_.y);
                                let _e1264_ = (_e1263_ & 2139095040u);
                                if (_e1264_ == 2139095040u) {
                                    phi_2984_ = true;
                                } else {
                                    phi_2984_ = (_e1264_ == 0u);
                                }
                                let _e1268_ = phi_2984_;
                                let _e1272_ = bitcast<u32>(_e1252_.z);
                                let _e1273_ = (_e1272_ & 2139095040u);
                                if (_e1273_ == 2139095040u) {
                                    phi_3001_ = true;
                                } else {
                                    phi_3001_ = (_e1273_ == 0u);
                                }
                                let _e1277_ = phi_3001_;
                                let _e1281_ = bitcast<u32>(_e1252_.w);
                                let _e1282_ = (_e1281_ & 2139095040u);
                                if (_e1282_ == 2139095040u) {
                                    phi_3018_ = true;
                                } else {
                                    phi_3018_ = (_e1282_ == 0u);
                                }
                                let _e1286_ = phi_3018_;
                                local_4_ = array<f32, 4>(bitcast<f32>(select(_e1254_, 0u, _e1259_)), bitcast<f32>(select(_e1263_, 0u, _e1268_)), bitcast<f32>(select(_e1272_, 0u, _e1277_)), bitcast<f32>(select(_e1281_, 0u, _e1286_)));
                                let _e1290_ = (_e1070_ + 5u);
                                let _e1291_ = (_e1290_ < _e193_);
                                if _e1291_ {
                                    if _e1291_ {
                                    } else {
                                        break;
                                    }
                                    let _e1294_ = tile_checkpoints.member[_e1290_];
                                    phi_3042_ = _e1294_;
                                } else {
                                    phi_3042_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e1296_ = phi_3042_;
                                let _e1298_ = bitcast<u32>(_e1296_.x);
                                let _e1299_ = (_e1298_ & 2139095040u);
                                if (_e1299_ == 2139095040u) {
                                    phi_3054_ = true;
                                } else {
                                    phi_3054_ = (_e1299_ == 0u);
                                }
                                let _e1303_ = phi_3054_;
                                let _e1307_ = bitcast<u32>(_e1296_.y);
                                let _e1308_ = (_e1307_ & 2139095040u);
                                if (_e1308_ == 2139095040u) {
                                    phi_3071_ = true;
                                } else {
                                    phi_3071_ = (_e1308_ == 0u);
                                }
                                let _e1312_ = phi_3071_;
                                let _e1316_ = bitcast<u32>(_e1296_.z);
                                let _e1317_ = (_e1316_ & 2139095040u);
                                if (_e1317_ == 2139095040u) {
                                    phi_3088_ = true;
                                } else {
                                    phi_3088_ = (_e1317_ == 0u);
                                }
                                let _e1321_ = phi_3088_;
                                let _e1325_ = bitcast<u32>(_e1296_.w);
                                let _e1326_ = (_e1325_ & 2139095040u);
                                if (_e1326_ == 2139095040u) {
                                    phi_3105_ = true;
                                } else {
                                    phi_3105_ = (_e1326_ == 0u);
                                }
                                let _e1330_ = phi_3105_;
                                local_5_ = array<f32, 4>(bitcast<f32>(select(_e1298_, 0u, _e1303_)), bitcast<f32>(select(_e1307_, 0u, _e1312_)), bitcast<f32>(select(_e1316_, 0u, _e1321_)), bitcast<f32>(select(_e1325_, 0u, _e1330_)));
                                let _e1334_ = (_e1070_ + 6u);
                                let _e1335_ = (_e1334_ < _e193_);
                                if _e1335_ {
                                    if _e1335_ {
                                    } else {
                                        break;
                                    }
                                    let _e1338_ = tile_checkpoints.member[_e1334_];
                                    phi_3129_ = _e1338_;
                                } else {
                                    phi_3129_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e1340_ = phi_3129_;
                                let _e1346_ = select(0f, _e1340_.x, (bitcast<f32>((bitcast<u32>(_e1340_.x) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                let _e1348_ = select(_e1346_, -4096f, (_e1346_ < -4096f));
                                let _e1356_ = select(0f, _e1340_.y, (bitcast<f32>((bitcast<u32>(_e1340_.y) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                let _e1358_ = select(_e1356_, -4096f, (_e1356_ < -4096f));
                                let _e1366_ = select(0f, _e1340_.z, (bitcast<f32>((bitcast<u32>(_e1340_.z) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                let _e1368_ = select(_e1366_, -4096f, (_e1366_ < -4096f));
                                let _e1376_ = select(0f, _e1340_.w, (bitcast<f32>((bitcast<u32>(_e1340_.w) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                let _e1378_ = select(_e1376_, -4096f, (_e1376_ < -4096f));
                                local_6_ = array<f32, 4>(select(_e1348_, 4096f, (_e1348_ > 4096f)), select(_e1358_, 4096f, (_e1358_ > 4096f)), select(_e1368_, 4096f, (_e1368_ > 4096f)), select(_e1378_, 4096f, (_e1378_ > 4096f)));
                                let _e1382_ = (_e1070_ + 7u);
                                let _e1383_ = (_e1382_ < _e193_);
                                if _e1383_ {
                                    if _e1383_ {
                                    } else {
                                        break;
                                    }
                                    let _e1386_ = tile_checkpoints.member[_e1382_];
                                    phi_3248_ = _e1386_;
                                } else {
                                    phi_3248_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e1388_ = phi_3248_;
                                let _e1394_ = select(0f, _e1388_.x, (bitcast<f32>((bitcast<u32>(_e1388_.x) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                let _e1396_ = select(_e1394_, -4096f, (_e1394_ < -4096f));
                                let _e1404_ = select(0f, _e1388_.y, (bitcast<f32>((bitcast<u32>(_e1388_.y) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                let _e1406_ = select(_e1404_, -4096f, (_e1404_ < -4096f));
                                let _e1414_ = select(0f, _e1388_.z, (bitcast<f32>((bitcast<u32>(_e1388_.z) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                let _e1416_ = select(_e1414_, -4096f, (_e1414_ < -4096f));
                                let _e1424_ = select(0f, _e1388_.w, (bitcast<f32>((bitcast<u32>(_e1388_.w) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                let _e1426_ = select(_e1424_, -4096f, (_e1424_ < -4096f));
                                local_7_ = array<f32, 4>(select(_e1396_, 4096f, (_e1396_ > 4096f)), select(_e1406_, 4096f, (_e1406_ > 4096f)), select(_e1416_, 4096f, (_e1416_ > 4096f)), select(_e1426_, 4096f, (_e1426_ > 4096f)));
                                let _e1430_ = (_e1070_ + 8u);
                                let _e1431_ = (_e1430_ < _e193_);
                                if _e1431_ {
                                    if _e1431_ {
                                    } else {
                                        break;
                                    }
                                    let _e1434_ = tile_checkpoints.member[_e1430_];
                                    phi_3367_ = _e1434_;
                                } else {
                                    phi_3367_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e1436_ = phi_3367_;
                                let _e1438_ = bitcast<u32>(_e1436_.x);
                                let _e1439_ = (_e1438_ & 2139095040u);
                                if (_e1439_ == 2139095040u) {
                                    phi_3379_ = true;
                                } else {
                                    phi_3379_ = (_e1439_ == 0u);
                                }
                                let _e1443_ = phi_3379_;
                                let _e1447_ = bitcast<u32>(_e1436_.y);
                                let _e1448_ = (_e1447_ & 2139095040u);
                                if (_e1448_ == 2139095040u) {
                                    phi_3396_ = true;
                                } else {
                                    phi_3396_ = (_e1448_ == 0u);
                                }
                                let _e1452_ = phi_3396_;
                                let _e1456_ = bitcast<u32>(_e1436_.z);
                                let _e1457_ = (_e1456_ & 2139095040u);
                                if (_e1457_ == 2139095040u) {
                                    phi_3413_ = true;
                                } else {
                                    phi_3413_ = (_e1457_ == 0u);
                                }
                                let _e1461_ = phi_3413_;
                                let _e1465_ = bitcast<u32>(_e1436_.w);
                                let _e1466_ = (_e1465_ & 2139095040u);
                                if (_e1466_ == 2139095040u) {
                                    phi_3430_ = true;
                                } else {
                                    phi_3430_ = (_e1466_ == 0u);
                                }
                                let _e1470_ = phi_3430_;
                                local_8_ = array<f32, 4>(bitcast<f32>(select(_e1438_, 0u, _e1443_)), bitcast<f32>(select(_e1447_, 0u, _e1452_)), bitcast<f32>(select(_e1456_, 0u, _e1461_)), bitcast<f32>(select(_e1465_, 0u, _e1470_)));
                                let _e1474_ = (_e1070_ + 9u);
                                let _e1475_ = (_e1474_ < _e193_);
                                if _e1475_ {
                                    if _e1475_ {
                                    } else {
                                        break;
                                    }
                                    let _e1478_ = tile_checkpoints.member[_e1474_];
                                    phi_3454_ = _e1478_;
                                } else {
                                    phi_3454_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e1480_ = phi_3454_;
                                let _e1482_ = bitcast<u32>(_e1480_.x);
                                let _e1483_ = (_e1482_ & 2139095040u);
                                if (_e1483_ == 2139095040u) {
                                    phi_3466_ = true;
                                } else {
                                    phi_3466_ = (_e1483_ == 0u);
                                }
                                let _e1487_ = phi_3466_;
                                let _e1491_ = bitcast<u32>(_e1480_.y);
                                let _e1492_ = (_e1491_ & 2139095040u);
                                if (_e1492_ == 2139095040u) {
                                    phi_3483_ = true;
                                } else {
                                    phi_3483_ = (_e1492_ == 0u);
                                }
                                let _e1496_ = phi_3483_;
                                let _e1500_ = bitcast<u32>(_e1480_.z);
                                let _e1501_ = (_e1500_ & 2139095040u);
                                if (_e1501_ == 2139095040u) {
                                    phi_3500_ = true;
                                } else {
                                    phi_3500_ = (_e1501_ == 0u);
                                }
                                let _e1505_ = phi_3500_;
                                let _e1509_ = bitcast<u32>(_e1480_.w);
                                let _e1510_ = (_e1509_ & 2139095040u);
                                if (_e1510_ == 2139095040u) {
                                    phi_3517_ = true;
                                } else {
                                    phi_3517_ = (_e1510_ == 0u);
                                }
                                let _e1514_ = phi_3517_;
                                local_9_ = array<f32, 4>(bitcast<f32>(select(_e1482_, 0u, _e1487_)), bitcast<f32>(select(_e1491_, 0u, _e1496_)), bitcast<f32>(select(_e1500_, 0u, _e1505_)), bitcast<f32>(select(_e1509_, 0u, _e1514_)));
                                let _e1518_ = (_e1070_ + 10u);
                                let _e1519_ = (_e1518_ < _e193_);
                                if _e1519_ {
                                    if _e1519_ {
                                    } else {
                                        break;
                                    }
                                    let _e1522_ = tile_checkpoints.member[_e1518_];
                                    phi_3541_ = _e1522_;
                                } else {
                                    phi_3541_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e1524_ = phi_3541_;
                                let _e1526_ = bitcast<u32>(_e1524_.x);
                                let _e1527_ = (_e1526_ & 2139095040u);
                                if (_e1527_ == 2139095040u) {
                                    phi_3553_ = true;
                                } else {
                                    phi_3553_ = (_e1527_ == 0u);
                                }
                                let _e1531_ = phi_3553_;
                                let _e1535_ = bitcast<u32>(_e1524_.y);
                                let _e1536_ = (_e1535_ & 2139095040u);
                                if (_e1536_ == 2139095040u) {
                                    phi_3570_ = true;
                                } else {
                                    phi_3570_ = (_e1536_ == 0u);
                                }
                                let _e1540_ = phi_3570_;
                                let _e1544_ = bitcast<u32>(_e1524_.z);
                                let _e1545_ = (_e1544_ & 2139095040u);
                                if (_e1545_ == 2139095040u) {
                                    phi_3587_ = true;
                                } else {
                                    phi_3587_ = (_e1545_ == 0u);
                                }
                                let _e1549_ = phi_3587_;
                                let _e1553_ = bitcast<u32>(_e1524_.w);
                                let _e1554_ = (_e1553_ & 2139095040u);
                                if (_e1554_ == 2139095040u) {
                                    phi_3604_ = true;
                                } else {
                                    phi_3604_ = (_e1554_ == 0u);
                                }
                                let _e1558_ = phi_3604_;
                                local_10_ = array<f32, 4>(bitcast<f32>(select(_e1526_, 0u, _e1531_)), bitcast<f32>(select(_e1535_, 0u, _e1540_)), bitcast<f32>(select(_e1544_, 0u, _e1549_)), bitcast<f32>(select(_e1553_, 0u, _e1558_)));
                                let _e1562_ = (_e1070_ + 11u);
                                let _e1563_ = (_e1562_ < _e193_);
                                if _e1563_ {
                                    if _e1563_ {
                                    } else {
                                        break;
                                    }
                                    let _e1566_ = tile_checkpoints.member[_e1562_];
                                    phi_3628_ = _e1566_;
                                } else {
                                    phi_3628_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e1568_ = phi_3628_;
                                let _e1570_ = bitcast<u32>(_e1568_.x);
                                let _e1571_ = (_e1570_ & 2139095040u);
                                if (_e1571_ == 2139095040u) {
                                    phi_3640_ = true;
                                } else {
                                    phi_3640_ = (_e1571_ == 0u);
                                }
                                let _e1575_ = phi_3640_;
                                let _e1579_ = bitcast<u32>(_e1568_.y);
                                let _e1580_ = (_e1579_ & 2139095040u);
                                if (_e1580_ == 2139095040u) {
                                    phi_3657_ = true;
                                } else {
                                    phi_3657_ = (_e1580_ == 0u);
                                }
                                let _e1584_ = phi_3657_;
                                let _e1588_ = bitcast<u32>(_e1568_.z);
                                let _e1589_ = (_e1588_ & 2139095040u);
                                if (_e1589_ == 2139095040u) {
                                    phi_3674_ = true;
                                } else {
                                    phi_3674_ = (_e1589_ == 0u);
                                }
                                let _e1593_ = phi_3674_;
                                let _e1597_ = bitcast<u32>(_e1568_.w);
                                let _e1598_ = (_e1597_ & 2139095040u);
                                if (_e1598_ == 2139095040u) {
                                    phi_3691_ = true;
                                } else {
                                    phi_3691_ = (_e1598_ == 0u);
                                }
                                let _e1602_ = phi_3691_;
                                local_11_ = array<f32, 4>(bitcast<f32>(select(_e1570_, 0u, _e1575_)), bitcast<f32>(select(_e1579_, 0u, _e1584_)), bitcast<f32>(select(_e1588_, 0u, _e1593_)), bitcast<f32>(select(_e1597_, 0u, _e1602_)));
                                phi_3705_ = type_15_(0u, 4u);
                                loop {
                                    let _e1607_ = phi_3705_;
                                    if (_e1607_.member < _e1607_.member_1_) {
                                        phi_3706_ = type_15_((_e1607_.member + 1u), _e1607_.member_1_);
                                        phi_3729_ = type_15_(1u, _e1607_.member);
                                    } else {
                                        phi_3706_ = _e1607_;
                                        phi_3729_ = type_15_(0u, u32());
                                    }
                                    let _e1620_ = phi_3706_;
                                    let _e1622_ = phi_3729_;
                                    let _e1626_ = (bitcast<i32>(_e1622_.member) != 0i);
                                    if _e1626_ {
                                        let _e1627_ = (_e1622_.member_1_ < 4u);
                                        if _e1627_ {
                                        } else {
                                            phi_33564_ = true;
                                            break;
                                        }
                                        let _e1629_ = local[_e1622_.member_1_];
                                        if (_e1622_.member_1_ < 256u) {
                                        } else {
                                            phi_33564_ = true;
                                            break;
                                        }
                                        aux_scratch[_e1622_.member_1_] = _e1629_;
                                        if _e1627_ {
                                        } else {
                                            phi_33564_ = true;
                                            break;
                                        }
                                        let _e1633_ = local_2_[_e1622_.member_1_];
                                        let _e1634_ = (4u + _e1622_.member_1_);
                                        if (_e1634_ < 256u) {
                                        } else {
                                            phi_33564_ = true;
                                            break;
                                        }
                                        aux_scratch[_e1634_] = _e1633_;
                                        if _e1627_ {
                                        } else {
                                            phi_33564_ = true;
                                            break;
                                        }
                                        let _e1638_ = local_1_[_e1622_.member_1_];
                                        let _e1639_ = (8u + _e1622_.member_1_);
                                        if (_e1639_ < 256u) {
                                        } else {
                                            phi_33564_ = true;
                                            break;
                                        }
                                        aux_scratch[_e1639_] = _e1638_;
                                        if _e1627_ {
                                        } else {
                                            phi_33564_ = true;
                                            break;
                                        }
                                        let _e1643_ = local_3_[_e1622_.member_1_];
                                        let _e1644_ = (12u + _e1622_.member_1_);
                                        if (_e1644_ < 256u) {
                                        } else {
                                            phi_33564_ = true;
                                            break;
                                        }
                                        aux_scratch[_e1644_] = _e1643_;
                                        if _e1627_ {
                                        } else {
                                            phi_33564_ = true;
                                            break;
                                        }
                                        let _e1648_ = local_4_[_e1622_.member_1_];
                                        let _e1649_ = (16u + _e1622_.member_1_);
                                        if (_e1649_ < 256u) {
                                        } else {
                                            phi_33564_ = true;
                                            break;
                                        }
                                        aux_scratch[_e1649_] = _e1648_;
                                        if _e1627_ {
                                        } else {
                                            phi_33564_ = true;
                                            break;
                                        }
                                        let _e1653_ = local_5_[_e1622_.member_1_];
                                        let _e1654_ = (20u + _e1622_.member_1_);
                                        if (_e1654_ < 256u) {
                                        } else {
                                            phi_33564_ = true;
                                            break;
                                        }
                                        aux_scratch[_e1654_] = _e1653_;
                                        if _e1627_ {
                                        } else {
                                            phi_33564_ = true;
                                            break;
                                        }
                                        let _e1658_ = local_6_[_e1622_.member_1_];
                                        let _e1659_ = (24u + _e1622_.member_1_);
                                        if (_e1659_ < 256u) {
                                        } else {
                                            phi_33564_ = true;
                                            break;
                                        }
                                        aux_scratch[_e1659_] = _e1658_;
                                        if _e1627_ {
                                        } else {
                                            phi_33564_ = true;
                                            break;
                                        }
                                        let _e1663_ = local_7_[_e1622_.member_1_];
                                        let _e1664_ = (28u + _e1622_.member_1_);
                                        if (_e1664_ < 256u) {
                                        } else {
                                            phi_33564_ = true;
                                            break;
                                        }
                                        aux_scratch[_e1664_] = _e1663_;
                                        if _e1627_ {
                                        } else {
                                            phi_33564_ = true;
                                            break;
                                        }
                                        let _e1668_ = local_8_[_e1622_.member_1_];
                                        let _e1669_ = (32u + _e1622_.member_1_);
                                        if (_e1669_ < 256u) {
                                        } else {
                                            phi_33564_ = true;
                                            break;
                                        }
                                        aux_scratch[_e1669_] = _e1668_;
                                        if _e1627_ {
                                        } else {
                                            phi_33564_ = true;
                                            break;
                                        }
                                        let _e1673_ = local_10_[_e1622_.member_1_];
                                        let _e1674_ = (36u + _e1622_.member_1_);
                                        if (_e1674_ < 256u) {
                                        } else {
                                            phi_33564_ = true;
                                            break;
                                        }
                                        aux_scratch[_e1674_] = _e1673_;
                                        if _e1627_ {
                                        } else {
                                            phi_33564_ = true;
                                            break;
                                        }
                                        let _e1678_ = local_9_[_e1622_.member_1_];
                                        let _e1679_ = (40u + _e1622_.member_1_);
                                        if (_e1679_ < 256u) {
                                        } else {
                                            phi_33564_ = true;
                                            break;
                                        }
                                        aux_scratch[_e1679_] = _e1678_;
                                        if _e1627_ {
                                        } else {
                                            phi_33564_ = true;
                                            break;
                                        }
                                        let _e1683_ = local_11_[_e1622_.member_1_];
                                        let _e1684_ = (44u + _e1622_.member_1_);
                                        if (_e1684_ < 256u) {
                                        } else {
                                            phi_33564_ = true;
                                            break;
                                        }
                                        aux_scratch[_e1684_] = _e1683_;
                                    }
                                    phi_3705_ = _e1620_;
                                    phi_33564_ = false;
                                    if !(_e1626_) {
                                        break;
                                    }
                                }
                                let _e1689_ = phi_33564_;
                                if _e1689_ {
                                    break;
                                }
                                phi_33983_ = _e1689_;
                            } else {
                                phi_33983_ = false;
                            }
                            let _e1691_ = phi_33983_;
                            phi_33982_ = _e1691_;
                            phi_3905_ = select(true, false, _e1066_);
                        } else {
                            phi_33982_ = false;
                            phi_3905_ = false;
                        }
                        let _e1694_ = phi_33982_;
                        let _e1696_ = phi_3905_;
                        phi_33981_ = _e1694_;
                        phi_3907_ = _e1066_;
                        phi_3911_ = _e1696_;
                        phi_3912_ = select(false, _e1066_, _e1067_);
                    } else {
                        phi_33981_ = false;
                        phi_3907_ = bool();
                        phi_3911_ = false;
                        phi_3912_ = false;
                    }
                    let _e1699_ = phi_33981_;
                    let _e1701_ = phi_3907_;
                    let _e1703_ = phi_3911_;
                    let _e1705_ = phi_3912_;
                    phi_33980_ = _e1699_;
                    phi_3913_ = _e1701_;
                    phi_3916_ = select(true, false, _e1065_);
                    phi_3917_ = _e1703_;
                    phi_3918_ = _e1705_;
                } else {
                    phi_33980_ = false;
                    phi_3913_ = bool();
                    phi_3916_ = true;
                    phi_3917_ = false;
                    phi_3918_ = false;
                }
                let _e1708_ = phi_33980_;
                let _e1710_ = phi_3913_;
                let _e1712_ = phi_3916_;
                let _e1714_ = phi_3917_;
                let _e1716_ = phi_3918_;
                if _e1712_ {
                    phi_3928_ = (_e196_ == 0u);
                } else {
                    phi_3928_ = _e1714_;
                }
                let _e1719_ = phi_3928_;
                let _e1720_ = select(_e1710_, false, _e1712_);
                if _e1719_ {
                    phi_3935_ = type_15_(0u, 48u);
                    loop {
                        let _e1723_ = phi_3935_;
                        if (_e1723_.member < _e1723_.member_1_) {
                            phi_3936_ = type_15_((_e1723_.member + 1u), _e1723_.member_1_);
                            phi_3959_ = type_15_(1u, _e1723_.member);
                        } else {
                            phi_3936_ = _e1723_;
                            phi_3959_ = type_15_(0u, u32());
                        }
                        let _e1736_ = phi_3936_;
                        let _e1738_ = phi_3959_;
                        let _e1742_ = (bitcast<i32>(_e1738_.member) != 0i);
                        if _e1742_ {
                            if (_e1738_.member_1_ < 256u) {
                            } else {
                                phi_33975_ = true;
                                break;
                            }
                            aux_scratch[_e1738_.member_1_] = 0f;
                        }
                        phi_3935_ = _e1736_;
                        phi_33975_ = _e1708_;
                        if !(_e1742_) {
                            break;
                        }
                    }
                    let _e1747_ = phi_33975_;
                    if _e1747_ {
                        break;
                    }
                    phi_34016_ = _e1747_;
                } else {
                    phi_34016_ = _e1708_;
                }
                let _e1749_ = phi_34016_;
                workgroupBarrier();
                phi_34013_ = _e1749_;
                phi_3985_ = type_15_(_e330_, _e332_);
                loop {
                    let _e1756_ = phi_34013_;
                    let _e1758_ = phi_3985_;
                    if (_e1758_.member < _e1758_.member_1_) {
                        phi_3986_ = type_15_((_e1758_.member + 1u), _e1758_.member_1_);
                        phi_4009_ = type_15_(1u, _e1758_.member);
                    } else {
                        phi_3986_ = _e1758_;
                        phi_4009_ = type_15_(0u, u32());
                    }
                    let _e1771_ = phi_3986_;
                    let _e1773_ = phi_4009_;
                    let _e1777_ = (bitcast<i32>(_e1773_.member) != 0i);
                    if _e1777_ {
                        let _e1779_ = (_e196_ == 0u);
                        if _e1779_ {
                            if select(select(_e1710_, _e1720_, _e1719_), _e1720_, select(true, false, select(select(_e1716_, false, _e1712_), true, _e1719_))) {
                                phi_4030_ = select(true, false, (_e1773_.member_1_ == _e262_));
                            } else {
                                phi_4030_ = true;
                            }
                            let _e1783_ = phi_4030_;
                            if _e1783_ {
                                let _e1786_ = (((_e232_ * _e255_) + _e1773_.member_1_) * 12u);
                                let _e1788_ = aux_scratch[0];
                                let _e1790_ = aux_scratch[1];
                                let _e1792_ = aux_scratch[2];
                                let _e1794_ = aux_scratch[3];
                                let _e1795_ = bitcast<u32>(_e1788_);
                                let _e1796_ = (_e1795_ & 2139095040u);
                                if (_e1796_ == 2139095040u) {
                                    phi_4078_ = true;
                                } else {
                                    phi_4078_ = (_e1796_ == 0u);
                                }
                                let _e1800_ = phi_4078_;
                                let _e1803_ = bitcast<u32>(_e1790_);
                                let _e1804_ = (_e1803_ & 2139095040u);
                                if (_e1804_ == 2139095040u) {
                                    phi_4094_ = true;
                                } else {
                                    phi_4094_ = (_e1804_ == 0u);
                                }
                                let _e1808_ = phi_4094_;
                                let _e1811_ = bitcast<u32>(_e1792_);
                                let _e1812_ = (_e1811_ & 2139095040u);
                                if (_e1812_ == 2139095040u) {
                                    phi_4110_ = true;
                                } else {
                                    phi_4110_ = (_e1812_ == 0u);
                                }
                                let _e1816_ = phi_4110_;
                                let _e1819_ = bitcast<u32>(_e1794_);
                                let _e1820_ = (_e1819_ & 2139095040u);
                                if (_e1820_ == 2139095040u) {
                                    phi_4126_ = true;
                                } else {
                                    phi_4126_ = (_e1820_ == 0u);
                                }
                                let _e1824_ = phi_4126_;
                                let _e1828_ = (_e1786_ < _e193_);
                                if _e1828_ {
                                    if _e1828_ {
                                    } else {
                                        phi_36230_ = true;
                                        break;
                                    }
                                    tile_checkpoints.member[_e1786_] = vec4<f32>(bitcast<f32>(select(_e1795_, 0u, _e1800_)), bitcast<f32>(select(_e1803_, 0u, _e1808_)), bitcast<f32>(select(_e1811_, 0u, _e1816_)), bitcast<f32>(select(_e1819_, 0u, _e1824_)));
                                }
                                let _e1831_ = (_e1786_ + 1u);
                                let _e1833_ = aux_scratch[8];
                                let _e1835_ = aux_scratch[9];
                                let _e1837_ = aux_scratch[10];
                                let _e1839_ = aux_scratch[11];
                                let _e1840_ = bitcast<u32>(_e1833_);
                                let _e1841_ = (_e1840_ & 2139095040u);
                                if (_e1841_ == 2139095040u) {
                                    phi_4185_ = true;
                                } else {
                                    phi_4185_ = (_e1841_ == 0u);
                                }
                                let _e1845_ = phi_4185_;
                                let _e1848_ = bitcast<u32>(_e1835_);
                                let _e1849_ = (_e1848_ & 2139095040u);
                                if (_e1849_ == 2139095040u) {
                                    phi_4201_ = true;
                                } else {
                                    phi_4201_ = (_e1849_ == 0u);
                                }
                                let _e1853_ = phi_4201_;
                                let _e1856_ = bitcast<u32>(_e1837_);
                                let _e1857_ = (_e1856_ & 2139095040u);
                                if (_e1857_ == 2139095040u) {
                                    phi_4217_ = true;
                                } else {
                                    phi_4217_ = (_e1857_ == 0u);
                                }
                                let _e1861_ = phi_4217_;
                                let _e1864_ = bitcast<u32>(_e1839_);
                                let _e1865_ = (_e1864_ & 2139095040u);
                                if (_e1865_ == 2139095040u) {
                                    phi_4233_ = true;
                                } else {
                                    phi_4233_ = (_e1865_ == 0u);
                                }
                                let _e1869_ = phi_4233_;
                                let _e1873_ = (_e1831_ < _e193_);
                                if _e1873_ {
                                    if _e1873_ {
                                    } else {
                                        phi_36230_ = true;
                                        break;
                                    }
                                    tile_checkpoints.member[_e1831_] = vec4<f32>(bitcast<f32>(select(_e1840_, 0u, _e1845_)), bitcast<f32>(select(_e1848_, 0u, _e1853_)), bitcast<f32>(select(_e1856_, 0u, _e1861_)), bitcast<f32>(select(_e1864_, 0u, _e1869_)));
                                }
                                let _e1876_ = (_e1786_ + 2u);
                                let _e1878_ = aux_scratch[4];
                                let _e1880_ = aux_scratch[5];
                                let _e1882_ = aux_scratch[6];
                                let _e1884_ = aux_scratch[7];
                                let _e1885_ = bitcast<u32>(_e1878_);
                                let _e1886_ = (_e1885_ & 2139095040u);
                                if (_e1886_ == 2139095040u) {
                                    phi_4292_ = true;
                                } else {
                                    phi_4292_ = (_e1886_ == 0u);
                                }
                                let _e1890_ = phi_4292_;
                                let _e1893_ = bitcast<u32>(_e1880_);
                                let _e1894_ = (_e1893_ & 2139095040u);
                                if (_e1894_ == 2139095040u) {
                                    phi_4308_ = true;
                                } else {
                                    phi_4308_ = (_e1894_ == 0u);
                                }
                                let _e1898_ = phi_4308_;
                                let _e1901_ = bitcast<u32>(_e1882_);
                                let _e1902_ = (_e1901_ & 2139095040u);
                                if (_e1902_ == 2139095040u) {
                                    phi_4324_ = true;
                                } else {
                                    phi_4324_ = (_e1902_ == 0u);
                                }
                                let _e1906_ = phi_4324_;
                                let _e1909_ = bitcast<u32>(_e1884_);
                                let _e1910_ = (_e1909_ & 2139095040u);
                                if (_e1910_ == 2139095040u) {
                                    phi_4340_ = true;
                                } else {
                                    phi_4340_ = (_e1910_ == 0u);
                                }
                                let _e1914_ = phi_4340_;
                                let _e1918_ = (_e1876_ < _e193_);
                                if _e1918_ {
                                    if _e1918_ {
                                    } else {
                                        phi_36230_ = true;
                                        break;
                                    }
                                    tile_checkpoints.member[_e1876_] = vec4<f32>(bitcast<f32>(select(_e1885_, 0u, _e1890_)), bitcast<f32>(select(_e1893_, 0u, _e1898_)), bitcast<f32>(select(_e1901_, 0u, _e1906_)), bitcast<f32>(select(_e1909_, 0u, _e1914_)));
                                }
                                let _e1921_ = (_e1786_ + 3u);
                                let _e1923_ = aux_scratch[12];
                                let _e1925_ = aux_scratch[13];
                                let _e1927_ = aux_scratch[14];
                                let _e1929_ = aux_scratch[15];
                                let _e1930_ = bitcast<u32>(_e1923_);
                                let _e1931_ = (_e1930_ & 2139095040u);
                                if (_e1931_ == 2139095040u) {
                                    phi_4399_ = true;
                                } else {
                                    phi_4399_ = (_e1931_ == 0u);
                                }
                                let _e1935_ = phi_4399_;
                                let _e1938_ = bitcast<u32>(_e1925_);
                                let _e1939_ = (_e1938_ & 2139095040u);
                                if (_e1939_ == 2139095040u) {
                                    phi_4415_ = true;
                                } else {
                                    phi_4415_ = (_e1939_ == 0u);
                                }
                                let _e1943_ = phi_4415_;
                                let _e1946_ = bitcast<u32>(_e1927_);
                                let _e1947_ = (_e1946_ & 2139095040u);
                                if (_e1947_ == 2139095040u) {
                                    phi_4431_ = true;
                                } else {
                                    phi_4431_ = (_e1947_ == 0u);
                                }
                                let _e1951_ = phi_4431_;
                                let _e1954_ = bitcast<u32>(_e1929_);
                                let _e1955_ = (_e1954_ & 2139095040u);
                                if (_e1955_ == 2139095040u) {
                                    phi_4447_ = true;
                                } else {
                                    phi_4447_ = (_e1955_ == 0u);
                                }
                                let _e1959_ = phi_4447_;
                                let _e1963_ = (_e1921_ < _e193_);
                                if _e1963_ {
                                    if _e1963_ {
                                    } else {
                                        phi_36230_ = true;
                                        break;
                                    }
                                    tile_checkpoints.member[_e1921_] = vec4<f32>(bitcast<f32>(select(_e1930_, 0u, _e1935_)), bitcast<f32>(select(_e1938_, 0u, _e1943_)), bitcast<f32>(select(_e1946_, 0u, _e1951_)), bitcast<f32>(select(_e1954_, 0u, _e1959_)));
                                }
                                let _e1966_ = (_e1786_ + 4u);
                                let _e1968_ = aux_scratch[16];
                                let _e1970_ = aux_scratch[17];
                                let _e1972_ = aux_scratch[18];
                                let _e1974_ = aux_scratch[19];
                                let _e1975_ = bitcast<u32>(_e1968_);
                                let _e1976_ = (_e1975_ & 2139095040u);
                                if (_e1976_ == 2139095040u) {
                                    phi_4506_ = true;
                                } else {
                                    phi_4506_ = (_e1976_ == 0u);
                                }
                                let _e1980_ = phi_4506_;
                                let _e1983_ = bitcast<u32>(_e1970_);
                                let _e1984_ = (_e1983_ & 2139095040u);
                                if (_e1984_ == 2139095040u) {
                                    phi_4522_ = true;
                                } else {
                                    phi_4522_ = (_e1984_ == 0u);
                                }
                                let _e1988_ = phi_4522_;
                                let _e1991_ = bitcast<u32>(_e1972_);
                                let _e1992_ = (_e1991_ & 2139095040u);
                                if (_e1992_ == 2139095040u) {
                                    phi_4538_ = true;
                                } else {
                                    phi_4538_ = (_e1992_ == 0u);
                                }
                                let _e1996_ = phi_4538_;
                                let _e1999_ = bitcast<u32>(_e1974_);
                                let _e2000_ = (_e1999_ & 2139095040u);
                                if (_e2000_ == 2139095040u) {
                                    phi_4554_ = true;
                                } else {
                                    phi_4554_ = (_e2000_ == 0u);
                                }
                                let _e2004_ = phi_4554_;
                                let _e2008_ = (_e1966_ < _e193_);
                                if _e2008_ {
                                    if _e2008_ {
                                    } else {
                                        phi_36230_ = true;
                                        break;
                                    }
                                    tile_checkpoints.member[_e1966_] = vec4<f32>(bitcast<f32>(select(_e1975_, 0u, _e1980_)), bitcast<f32>(select(_e1983_, 0u, _e1988_)), bitcast<f32>(select(_e1991_, 0u, _e1996_)), bitcast<f32>(select(_e1999_, 0u, _e2004_)));
                                }
                                let _e2011_ = (_e1786_ + 5u);
                                let _e2013_ = aux_scratch[20];
                                let _e2015_ = aux_scratch[21];
                                let _e2017_ = aux_scratch[22];
                                let _e2019_ = aux_scratch[23];
                                let _e2020_ = bitcast<u32>(_e2013_);
                                let _e2021_ = (_e2020_ & 2139095040u);
                                if (_e2021_ == 2139095040u) {
                                    phi_4613_ = true;
                                } else {
                                    phi_4613_ = (_e2021_ == 0u);
                                }
                                let _e2025_ = phi_4613_;
                                let _e2028_ = bitcast<u32>(_e2015_);
                                let _e2029_ = (_e2028_ & 2139095040u);
                                if (_e2029_ == 2139095040u) {
                                    phi_4629_ = true;
                                } else {
                                    phi_4629_ = (_e2029_ == 0u);
                                }
                                let _e2033_ = phi_4629_;
                                let _e2036_ = bitcast<u32>(_e2017_);
                                let _e2037_ = (_e2036_ & 2139095040u);
                                if (_e2037_ == 2139095040u) {
                                    phi_4645_ = true;
                                } else {
                                    phi_4645_ = (_e2037_ == 0u);
                                }
                                let _e2041_ = phi_4645_;
                                let _e2044_ = bitcast<u32>(_e2019_);
                                let _e2045_ = (_e2044_ & 2139095040u);
                                if (_e2045_ == 2139095040u) {
                                    phi_4661_ = true;
                                } else {
                                    phi_4661_ = (_e2045_ == 0u);
                                }
                                let _e2049_ = phi_4661_;
                                let _e2053_ = (_e2011_ < _e193_);
                                if _e2053_ {
                                    if _e2053_ {
                                    } else {
                                        phi_36230_ = true;
                                        break;
                                    }
                                    tile_checkpoints.member[_e2011_] = vec4<f32>(bitcast<f32>(select(_e2020_, 0u, _e2025_)), bitcast<f32>(select(_e2028_, 0u, _e2033_)), bitcast<f32>(select(_e2036_, 0u, _e2041_)), bitcast<f32>(select(_e2044_, 0u, _e2049_)));
                                }
                                let _e2056_ = (_e1786_ + 6u);
                                let _e2058_ = aux_scratch[24];
                                let _e2060_ = aux_scratch[25];
                                let _e2062_ = aux_scratch[26];
                                let _e2064_ = aux_scratch[27];
                                let _e2065_ = bitcast<u32>(_e2058_);
                                let _e2066_ = (_e2065_ & 2139095040u);
                                if (_e2066_ == 2139095040u) {
                                    phi_4720_ = true;
                                } else {
                                    phi_4720_ = (_e2066_ == 0u);
                                }
                                let _e2070_ = phi_4720_;
                                let _e2073_ = bitcast<u32>(_e2060_);
                                let _e2074_ = (_e2073_ & 2139095040u);
                                if (_e2074_ == 2139095040u) {
                                    phi_4736_ = true;
                                } else {
                                    phi_4736_ = (_e2074_ == 0u);
                                }
                                let _e2078_ = phi_4736_;
                                let _e2081_ = bitcast<u32>(_e2062_);
                                let _e2082_ = (_e2081_ & 2139095040u);
                                if (_e2082_ == 2139095040u) {
                                    phi_4752_ = true;
                                } else {
                                    phi_4752_ = (_e2082_ == 0u);
                                }
                                let _e2086_ = phi_4752_;
                                let _e2089_ = bitcast<u32>(_e2064_);
                                let _e2090_ = (_e2089_ & 2139095040u);
                                if (_e2090_ == 2139095040u) {
                                    phi_4768_ = true;
                                } else {
                                    phi_4768_ = (_e2090_ == 0u);
                                }
                                let _e2094_ = phi_4768_;
                                let _e2098_ = (_e2056_ < _e193_);
                                if _e2098_ {
                                    if _e2098_ {
                                    } else {
                                        phi_36230_ = true;
                                        break;
                                    }
                                    tile_checkpoints.member[_e2056_] = vec4<f32>(bitcast<f32>(select(_e2065_, 0u, _e2070_)), bitcast<f32>(select(_e2073_, 0u, _e2078_)), bitcast<f32>(select(_e2081_, 0u, _e2086_)), bitcast<f32>(select(_e2089_, 0u, _e2094_)));
                                }
                                let _e2101_ = (_e1786_ + 7u);
                                let _e2103_ = aux_scratch[28];
                                let _e2105_ = aux_scratch[29];
                                let _e2107_ = aux_scratch[30];
                                let _e2109_ = aux_scratch[31];
                                let _e2110_ = bitcast<u32>(_e2103_);
                                let _e2111_ = (_e2110_ & 2139095040u);
                                if (_e2111_ == 2139095040u) {
                                    phi_4827_ = true;
                                } else {
                                    phi_4827_ = (_e2111_ == 0u);
                                }
                                let _e2115_ = phi_4827_;
                                let _e2118_ = bitcast<u32>(_e2105_);
                                let _e2119_ = (_e2118_ & 2139095040u);
                                if (_e2119_ == 2139095040u) {
                                    phi_4843_ = true;
                                } else {
                                    phi_4843_ = (_e2119_ == 0u);
                                }
                                let _e2123_ = phi_4843_;
                                let _e2126_ = bitcast<u32>(_e2107_);
                                let _e2127_ = (_e2126_ & 2139095040u);
                                if (_e2127_ == 2139095040u) {
                                    phi_4859_ = true;
                                } else {
                                    phi_4859_ = (_e2127_ == 0u);
                                }
                                let _e2131_ = phi_4859_;
                                let _e2134_ = bitcast<u32>(_e2109_);
                                let _e2135_ = (_e2134_ & 2139095040u);
                                if (_e2135_ == 2139095040u) {
                                    phi_4875_ = true;
                                } else {
                                    phi_4875_ = (_e2135_ == 0u);
                                }
                                let _e2139_ = phi_4875_;
                                let _e2143_ = (_e2101_ < _e193_);
                                if _e2143_ {
                                    if _e2143_ {
                                    } else {
                                        phi_36230_ = true;
                                        break;
                                    }
                                    tile_checkpoints.member[_e2101_] = vec4<f32>(bitcast<f32>(select(_e2110_, 0u, _e2115_)), bitcast<f32>(select(_e2118_, 0u, _e2123_)), bitcast<f32>(select(_e2126_, 0u, _e2131_)), bitcast<f32>(select(_e2134_, 0u, _e2139_)));
                                }
                                let _e2146_ = (_e1786_ + 8u);
                                let _e2148_ = aux_scratch[32];
                                let _e2150_ = aux_scratch[33];
                                let _e2152_ = aux_scratch[34];
                                let _e2154_ = aux_scratch[35];
                                let _e2155_ = bitcast<u32>(_e2148_);
                                let _e2156_ = (_e2155_ & 2139095040u);
                                if (_e2156_ == 2139095040u) {
                                    phi_4934_ = true;
                                } else {
                                    phi_4934_ = (_e2156_ == 0u);
                                }
                                let _e2160_ = phi_4934_;
                                let _e2163_ = bitcast<u32>(_e2150_);
                                let _e2164_ = (_e2163_ & 2139095040u);
                                if (_e2164_ == 2139095040u) {
                                    phi_4950_ = true;
                                } else {
                                    phi_4950_ = (_e2164_ == 0u);
                                }
                                let _e2168_ = phi_4950_;
                                let _e2171_ = bitcast<u32>(_e2152_);
                                let _e2172_ = (_e2171_ & 2139095040u);
                                if (_e2172_ == 2139095040u) {
                                    phi_4966_ = true;
                                } else {
                                    phi_4966_ = (_e2172_ == 0u);
                                }
                                let _e2176_ = phi_4966_;
                                let _e2179_ = bitcast<u32>(_e2154_);
                                let _e2180_ = (_e2179_ & 2139095040u);
                                if (_e2180_ == 2139095040u) {
                                    phi_4982_ = true;
                                } else {
                                    phi_4982_ = (_e2180_ == 0u);
                                }
                                let _e2184_ = phi_4982_;
                                let _e2188_ = (_e2146_ < _e193_);
                                if _e2188_ {
                                    if _e2188_ {
                                    } else {
                                        phi_36230_ = true;
                                        break;
                                    }
                                    tile_checkpoints.member[_e2146_] = vec4<f32>(bitcast<f32>(select(_e2155_, 0u, _e2160_)), bitcast<f32>(select(_e2163_, 0u, _e2168_)), bitcast<f32>(select(_e2171_, 0u, _e2176_)), bitcast<f32>(select(_e2179_, 0u, _e2184_)));
                                }
                                let _e2191_ = (_e1786_ + 9u);
                                let _e2193_ = aux_scratch[40];
                                let _e2195_ = aux_scratch[41];
                                let _e2197_ = aux_scratch[42];
                                let _e2199_ = aux_scratch[43];
                                let _e2200_ = bitcast<u32>(_e2193_);
                                let _e2201_ = (_e2200_ & 2139095040u);
                                if (_e2201_ == 2139095040u) {
                                    phi_5041_ = true;
                                } else {
                                    phi_5041_ = (_e2201_ == 0u);
                                }
                                let _e2205_ = phi_5041_;
                                let _e2208_ = bitcast<u32>(_e2195_);
                                let _e2209_ = (_e2208_ & 2139095040u);
                                if (_e2209_ == 2139095040u) {
                                    phi_5057_ = true;
                                } else {
                                    phi_5057_ = (_e2209_ == 0u);
                                }
                                let _e2213_ = phi_5057_;
                                let _e2216_ = bitcast<u32>(_e2197_);
                                let _e2217_ = (_e2216_ & 2139095040u);
                                if (_e2217_ == 2139095040u) {
                                    phi_5073_ = true;
                                } else {
                                    phi_5073_ = (_e2217_ == 0u);
                                }
                                let _e2221_ = phi_5073_;
                                let _e2224_ = bitcast<u32>(_e2199_);
                                let _e2225_ = (_e2224_ & 2139095040u);
                                if (_e2225_ == 2139095040u) {
                                    phi_5089_ = true;
                                } else {
                                    phi_5089_ = (_e2225_ == 0u);
                                }
                                let _e2229_ = phi_5089_;
                                let _e2233_ = (_e2191_ < _e193_);
                                if _e2233_ {
                                    if _e2233_ {
                                    } else {
                                        phi_36230_ = true;
                                        break;
                                    }
                                    tile_checkpoints.member[_e2191_] = vec4<f32>(bitcast<f32>(select(_e2200_, 0u, _e2205_)), bitcast<f32>(select(_e2208_, 0u, _e2213_)), bitcast<f32>(select(_e2216_, 0u, _e2221_)), bitcast<f32>(select(_e2224_, 0u, _e2229_)));
                                }
                                let _e2236_ = (_e1786_ + 10u);
                                let _e2238_ = aux_scratch[36];
                                let _e2240_ = aux_scratch[37];
                                let _e2242_ = aux_scratch[38];
                                let _e2244_ = aux_scratch[39];
                                let _e2245_ = bitcast<u32>(_e2238_);
                                let _e2246_ = (_e2245_ & 2139095040u);
                                if (_e2246_ == 2139095040u) {
                                    phi_5148_ = true;
                                } else {
                                    phi_5148_ = (_e2246_ == 0u);
                                }
                                let _e2250_ = phi_5148_;
                                let _e2253_ = bitcast<u32>(_e2240_);
                                let _e2254_ = (_e2253_ & 2139095040u);
                                if (_e2254_ == 2139095040u) {
                                    phi_5164_ = true;
                                } else {
                                    phi_5164_ = (_e2254_ == 0u);
                                }
                                let _e2258_ = phi_5164_;
                                let _e2261_ = bitcast<u32>(_e2242_);
                                let _e2262_ = (_e2261_ & 2139095040u);
                                if (_e2262_ == 2139095040u) {
                                    phi_5180_ = true;
                                } else {
                                    phi_5180_ = (_e2262_ == 0u);
                                }
                                let _e2266_ = phi_5180_;
                                let _e2269_ = bitcast<u32>(_e2244_);
                                let _e2270_ = (_e2269_ & 2139095040u);
                                if (_e2270_ == 2139095040u) {
                                    phi_5196_ = true;
                                } else {
                                    phi_5196_ = (_e2270_ == 0u);
                                }
                                let _e2274_ = phi_5196_;
                                let _e2278_ = (_e2236_ < _e193_);
                                if _e2278_ {
                                    if _e2278_ {
                                    } else {
                                        phi_36230_ = true;
                                        break;
                                    }
                                    tile_checkpoints.member[_e2236_] = vec4<f32>(bitcast<f32>(select(_e2245_, 0u, _e2250_)), bitcast<f32>(select(_e2253_, 0u, _e2258_)), bitcast<f32>(select(_e2261_, 0u, _e2266_)), bitcast<f32>(select(_e2269_, 0u, _e2274_)));
                                }
                                let _e2281_ = (_e1786_ + 11u);
                                let _e2283_ = aux_scratch[44];
                                let _e2285_ = aux_scratch[45];
                                let _e2287_ = aux_scratch[46];
                                let _e2289_ = aux_scratch[47];
                                let _e2290_ = bitcast<u32>(_e2283_);
                                let _e2291_ = (_e2290_ & 2139095040u);
                                if (_e2291_ == 2139095040u) {
                                    phi_5255_ = true;
                                } else {
                                    phi_5255_ = (_e2291_ == 0u);
                                }
                                let _e2295_ = phi_5255_;
                                let _e2298_ = bitcast<u32>(_e2285_);
                                let _e2299_ = (_e2298_ & 2139095040u);
                                if (_e2299_ == 2139095040u) {
                                    phi_5271_ = true;
                                } else {
                                    phi_5271_ = (_e2299_ == 0u);
                                }
                                let _e2303_ = phi_5271_;
                                let _e2306_ = bitcast<u32>(_e2287_);
                                let _e2307_ = (_e2306_ & 2139095040u);
                                if (_e2307_ == 2139095040u) {
                                    phi_5287_ = true;
                                } else {
                                    phi_5287_ = (_e2307_ == 0u);
                                }
                                let _e2311_ = phi_5287_;
                                let _e2314_ = bitcast<u32>(_e2289_);
                                let _e2315_ = (_e2314_ & 2139095040u);
                                if (_e2315_ == 2139095040u) {
                                    phi_5303_ = true;
                                } else {
                                    phi_5303_ = (_e2315_ == 0u);
                                }
                                let _e2319_ = phi_5303_;
                                let _e2323_ = (_e2281_ < _e193_);
                                if _e2323_ {
                                    if _e2323_ {
                                    } else {
                                        phi_36230_ = true;
                                        break;
                                    }
                                    tile_checkpoints.member[_e2281_] = vec4<f32>(bitcast<f32>(select(_e2290_, 0u, _e2295_)), bitcast<f32>(select(_e2298_, 0u, _e2303_)), bitcast<f32>(select(_e2306_, 0u, _e2311_)), bitcast<f32>(select(_e2314_, 0u, _e2319_)));
                                }
                            }
                        }
                        workgroupBarrier();
                        phi_34010_ = _e1756_;
                        phi_5322_ = type_15_(0u, 2u);
                        loop {
                            let _e2327_ = phi_34010_;
                            let _e2329_ = phi_5322_;
                            if (_e2329_.member < _e2329_.member_1_) {
                                phi_5323_ = type_15_((_e2329_.member + 1u), _e2329_.member_1_);
                                phi_5346_ = type_15_(1u, _e2329_.member);
                            } else {
                                phi_5323_ = _e2329_;
                                phi_5346_ = type_15_(0u, u32());
                            }
                            let _e2342_ = phi_5323_;
                            let _e2344_ = phi_5346_;
                            let _e2348_ = (bitcast<i32>(_e2344_.member) != 0i);
                            if _e2348_ {
                                let _e2350_ = ((_e1773_.member_1_ * 256u) + (_e2344_.member_1_ * 128u));
                                if (_e243_ > _e2350_) {
                                    phi_5361_ = (_e243_ - _e2350_);
                                } else {
                                    phi_5361_ = 0u;
                                }
                                let _e2354_ = phi_5361_;
                                let _e2356_ = select(_e2354_, 128u, (128u < _e2354_));
                                let _e2357_ = (_e2356_ > 0u);
                                if _e2357_ {
                                    let _e2358_ = (_e197_ < _e2356_);
                                    let _e2361_ = ((_e232_ * _e243_) + (_e2350_ + _e197_));
                                    let _e2362_ = (_e2361_ * 2u);
                                    if _e2358_ {
                                        let _e2363_ = (_e2362_ < _e189_);
                                        if _e2363_ {
                                            if _e2363_ {
                                            } else {
                                                phi_36224_ = true;
                                                break;
                                            }
                                            let _e2366_ = core_inputs.member[_e2362_];
                                            phi_5390_ = _e2366_;
                                        } else {
                                            phi_5390_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        }
                                        let _e2368_ = phi_5390_;
                                        let _e2369_ = (_e2362_ + 1u);
                                        let _e2370_ = (_e2369_ < _e189_);
                                        if _e2370_ {
                                            if _e2370_ {
                                            } else {
                                                phi_36224_ = true;
                                                break;
                                            }
                                            let _e2373_ = core_inputs.member[_e2369_];
                                            phi_5403_ = _e2373_;
                                        } else {
                                            phi_5403_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        }
                                        let _e2375_ = phi_5403_;
                                        phi_5404_ = _e2375_;
                                        phi_5405_ = _e2368_;
                                    } else {
                                        phi_5404_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_5405_ = vec4<f32>(0f, 0f, 0f, 0f);
                                    }
                                    let _e2377_ = phi_5404_;
                                    let _e2379_ = phi_5405_;
                                    phi_34005_ = _e2327_;
                                    phi_5408_ = type_15_(0u, 4u);
                                    loop {
                                        let _e2381_ = phi_34005_;
                                        let _e2383_ = phi_5408_;
                                        if (_e2383_.member < _e2383_.member_1_) {
                                            phi_5409_ = type_15_((_e2383_.member + 1u), _e2383_.member_1_);
                                            phi_5432_ = type_15_(1u, _e2383_.member);
                                        } else {
                                            phi_5409_ = _e2383_;
                                            phi_5432_ = type_15_(0u, u32());
                                        }
                                        let _e2396_ = phi_5409_;
                                        let _e2398_ = phi_5432_;
                                        let _e2402_ = (bitcast<i32>(_e2398_.member) != 0i);
                                        if _e2402_ {
                                            let _e2403_ = (_e2398_.member_1_ & 3u);
                                            switch bitcast<i32>(_e2403_) {
                                                case 0: {
                                                    phi_5450_ = _e360_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_5450_ = _e360_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_5450_ = _e360_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_5450_ = _e360_.w;
                                                    break;
                                                }
                                            }
                                            let _e2410_ = phi_5450_;
                                            switch bitcast<i32>(_e2403_) {
                                                case 0: {
                                                    phi_5461_ = _e437_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_5461_ = _e437_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_5461_ = _e437_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_5461_ = _e437_.w;
                                                    break;
                                                }
                                            }
                                            let _e2417_ = phi_5461_;
                                            switch bitcast<i32>(_e2403_) {
                                                case 0: {
                                                    phi_5637_ = _e339_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_5637_ = _e339_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_5637_ = _e339_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_5637_ = _e339_.w;
                                                    break;
                                                }
                                            }
                                            let _e2424_ = phi_5637_;
                                            switch bitcast<i32>(_e2403_) {
                                                case 0: {
                                                    phi_5648_ = _e346_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_5648_ = _e346_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_5648_ = _e346_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_5648_ = _e346_.w;
                                                    break;
                                                }
                                            }
                                            let _e2431_ = phi_5648_;
                                            switch bitcast<i32>(_e2403_) {
                                                case 0: {
                                                    phi_5659_ = _e353_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_5659_ = _e353_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_5659_ = _e353_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_5659_ = _e353_.w;
                                                    break;
                                                }
                                            }
                                            let _e2438_ = phi_5659_;
                                            switch bitcast<i32>(_e2403_) {
                                                case 0: {
                                                    phi_5671_ = _e367_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_5671_ = _e367_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_5671_ = _e367_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_5671_ = _e367_.w;
                                                    break;
                                                }
                                            }
                                            let _e2445_ = phi_5671_;
                                            switch bitcast<i32>(_e2403_) {
                                                case 0: {
                                                    phi_5682_ = _e374_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_5682_ = _e374_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_5682_ = _e374_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_5682_ = _e374_.w;
                                                    break;
                                                }
                                            }
                                            let _e2452_ = phi_5682_;
                                            switch bitcast<i32>(_e2403_) {
                                                case 0: {
                                                    phi_5693_ = _e381_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_5693_ = _e381_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_5693_ = _e381_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_5693_ = _e381_.w;
                                                    break;
                                                }
                                            }
                                            let _e2459_ = phi_5693_;
                                            switch bitcast<i32>(_e2403_) {
                                                case 0: {
                                                    phi_5704_ = _e388_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_5704_ = _e388_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_5704_ = _e388_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_5704_ = _e388_.w;
                                                    break;
                                                }
                                            }
                                            let _e2466_ = phi_5704_;
                                            switch bitcast<i32>(_e2403_) {
                                                case 0: {
                                                    phi_5919_ = _e444_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_5919_ = _e444_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_5919_ = _e444_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_5919_ = _e444_.w;
                                                    break;
                                                }
                                            }
                                            let _e2473_ = phi_5919_;
                                            if _e2358_ {
                                                let _e2475_ = select(_e2379_, _e2377_, vec4(_e200_));
                                                switch bitcast<i32>(_e2403_) {
                                                    case 0: {
                                                        phi_6437_ = _e2475_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_6437_ = _e2475_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_6437_ = _e2475_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_6437_ = _e2475_.w;
                                                        break;
                                                    }
                                                }
                                                let _e2482_ = phi_6437_;
                                                let _e2483_ = bitcast<u32>(_e2482_);
                                                let _e2484_ = (_e2483_ & 2139095040u);
                                                if (_e2484_ == 2139095040u) {
                                                    phi_6448_ = true;
                                                } else {
                                                    phi_6448_ = (_e2484_ == 0u);
                                                }
                                                let _e2488_ = phi_6448_;
                                                phi_6454_ = bitcast<f32>(select(_e2483_, 0u, _e2488_));
                                            } else {
                                                phi_6454_ = 0f;
                                            }
                                            let _e2492_ = phi_6454_;
                                            if _e200_ {
                                                phi_6459_ = (8u + _e2398_.member_1_);
                                            } else {
                                                phi_6459_ = _e2398_.member_1_;
                                            }
                                            let _e2495_ = phi_6459_;
                                            if _e200_ {
                                                phi_6465_ = (12u + _e2398_.member_1_);
                                            } else {
                                                phi_6465_ = (4u + _e2398_.member_1_);
                                            }
                                            let _e2499_ = phi_6465_;
                                            if _e240_ {
                                                if _e200_ {
                                                    phi_6474_ = (40u + _e2398_.member_1_);
                                                } else {
                                                    phi_6474_ = (32u + _e2398_.member_1_);
                                                }
                                                let _e2719_ = phi_6474_;
                                                if _e200_ {
                                                    phi_6480_ = (44u + _e2398_.member_1_);
                                                } else {
                                                    phi_6480_ = (36u + _e2398_.member_1_);
                                                }
                                                let _e2723_ = phi_6480_;
                                                let _e2725_ = select(0.00001f, _e2417_, (_e2417_ > 0.00001f));
                                                let _e2727_ = select(0f, _e2410_, (_e2410_ > 0f));
                                                if (_e2727_ != _e2727_) {
                                                    phi_23554_ = true;
                                                } else {
                                                    phi_23554_ = (0f >= _e2727_);
                                                }
                                                let _e2731_ = phi_23554_;
                                                let _e2732_ = select(_e2727_, 0f, _e2731_);
                                                if (_e2725_ != _e2725_) {
                                                    phi_23614_ = true;
                                                } else {
                                                    phi_23614_ = (0.00001f >= _e2725_);
                                                }
                                                let _e2736_ = phi_23614_;
                                                let _e2737_ = select(_e2725_, 0.00001f, _e2736_);
                                                if (_e2732_ != _e2732_) {
                                                    phi_23674_ = true;
                                                } else {
                                                    phi_23674_ = (0f >= _e2732_);
                                                }
                                                let _e2741_ = phi_23674_;
                                                let _e2745_ = (1f + (_e2737_ * (_e2737_ + select(_e2732_, 0f, _e2741_))));
                                                let _e2748_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2745_)));
                                                let _e2752_ = (_e2748_ + (_e2748_ * (1f - (_e2745_ * _e2748_))));
                                                let _e2756_ = (_e2752_ + (_e2752_ * (1f - (_e2745_ * _e2752_))));
                                                let _e2757_ = (_e2737_ * _e2756_);
                                                let _e2758_ = (_e2737_ * _e2757_);
                                                if (_e2719_ < 256u) {
                                                } else {
                                                    phi_34186_ = true;
                                                    break;
                                                }
                                                let _e2761_ = aux_scratch[_e2719_];
                                                if (_e2723_ < 256u) {
                                                } else {
                                                    phi_34186_ = true;
                                                    break;
                                                }
                                                let _e2764_ = aux_scratch[_e2723_];
                                                let _e2766_ = select(0u, 256u, _e200_);
                                                let _e2767_ = (_e2757_ + _e2757_);
                                                let _e2768_ = (_e2758_ + _e2758_);
                                                let _e2770_ = ((_e2756_ + _e2756_) - 1f);
                                                let _e2771_ = -(_e2767_);
                                                let _e2772_ = (1f - _e2768_);
                                                if _e2358_ {
                                                    phi_6625_ = (_e2767_ * _e2492_);
                                                } else {
                                                    phi_6625_ = 0f;
                                                }
                                                let _e2775_ = phi_6625_;
                                                if _e2358_ {
                                                    phi_6630_ = (_e2768_ * _e2492_);
                                                } else {
                                                    phi_6630_ = 0f;
                                                }
                                                let _e2778_ = phi_6630_;
                                                let _e2779_ = (_e197_ == 0u);
                                                if _e2779_ {
                                                    if _e2357_ {
                                                        phi_6647_ = (_e2778_ + ((_e2767_ * _e2761_) + (_e2772_ * _e2764_)));
                                                        phi_6648_ = (_e2775_ + ((_e2770_ * _e2761_) + (_e2771_ * _e2764_)));
                                                    } else {
                                                        phi_6647_ = _e2778_;
                                                        phi_6648_ = _e2775_;
                                                    }
                                                    let _e2789_ = phi_6647_;
                                                    let _e2791_ = phi_6648_;
                                                    phi_6649_ = _e2789_;
                                                    phi_6650_ = _e2791_;
                                                } else {
                                                    phi_6649_ = _e2778_;
                                                    phi_6650_ = _e2775_;
                                                }
                                                let _e2793_ = phi_6649_;
                                                let _e2795_ = phi_6650_;
                                                let _e2796_ = (_e2766_ + _e197_);
                                                let _e2797_ = (_e2796_ < 1536u);
                                                if _e2797_ {
                                                } else {
                                                    phi_34186_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e2796_] = _e2795_;
                                                let _e2799_ = (_e2766_ + 128u);
                                                let _e2800_ = (_e2799_ + _e197_);
                                                let _e2801_ = (_e2800_ < 1536u);
                                                if _e2801_ {
                                                } else {
                                                    phi_34186_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e2800_] = _e2793_;
                                                workgroupBarrier();
                                                phi_6667_ = _e2772_;
                                                phi_6670_ = _e2767_;
                                                phi_6672_ = _e2771_;
                                                phi_6674_ = _e2770_;
                                                phi_6676_ = 1u;
                                                phi_6678_ = _e2793_;
                                                phi_6680_ = _e2795_;
                                                loop {
                                                    let _e2804_ = phi_6667_;
                                                    let _e2806_ = phi_6670_;
                                                    let _e2808_ = phi_6672_;
                                                    let _e2810_ = phi_6674_;
                                                    let _e2812_ = phi_6676_;
                                                    let _e2814_ = phi_6678_;
                                                    let _e2816_ = phi_6680_;
                                                    let _e2817_ = (_e2812_ < 128u);
                                                    if _e2817_ {
                                                        if (_e197_ >= _e2812_) {
                                                            let _e2820_ = ((_e197_ - _e2812_) & 127u);
                                                            let _e2821_ = (_e2766_ + _e2820_);
                                                            if (_e2821_ < 1536u) {
                                                            } else {
                                                                phi_34136_ = true;
                                                                break;
                                                            }
                                                            let _e2824_ = scan_scratch[_e2821_];
                                                            let _e2825_ = (_e2799_ + _e2820_);
                                                            if (_e2825_ < 1536u) {
                                                            } else {
                                                                phi_34136_ = true;
                                                                break;
                                                            }
                                                            let _e2828_ = scan_scratch[_e2825_];
                                                            phi_6719_ = (((_e2806_ * _e2824_) + (_e2804_ * _e2828_)) + _e2814_);
                                                            phi_6720_ = (((_e2810_ * _e2824_) + (_e2808_ * _e2828_)) + _e2816_);
                                                        } else {
                                                            phi_6719_ = _e2814_;
                                                            phi_6720_ = _e2816_;
                                                        }
                                                        let _e2838_ = phi_6719_;
                                                        let _e2840_ = phi_6720_;
                                                        workgroupBarrier();
                                                        if _e2797_ {
                                                        } else {
                                                            phi_34136_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e2796_] = _e2840_;
                                                        if _e2801_ {
                                                        } else {
                                                            phi_34136_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e2800_] = _e2838_;
                                                        let _e2844_ = (_e2810_ + _e2804_);
                                                        workgroupBarrier();
                                                        phi_6668_ = ((_e2806_ * _e2808_) + (_e2804_ * _e2804_));
                                                        phi_6671_ = (_e2806_ * _e2844_);
                                                        phi_6673_ = (_e2808_ * _e2844_);
                                                        phi_6675_ = ((_e2810_ * _e2810_) + (_e2808_ * _e2806_));
                                                        phi_6677_ = (_e2812_ << bitcast<u32>(1i));
                                                        phi_6679_ = _e2838_;
                                                        phi_6681_ = _e2840_;
                                                    } else {
                                                        phi_6668_ = f32();
                                                        phi_6671_ = f32();
                                                        phi_6673_ = f32();
                                                        phi_6675_ = f32();
                                                        phi_6677_ = u32();
                                                        phi_6679_ = f32();
                                                        phi_6681_ = f32();
                                                    }
                                                    let _e2853_ = phi_6668_;
                                                    let _e2855_ = phi_6671_;
                                                    let _e2857_ = phi_6673_;
                                                    let _e2859_ = phi_6675_;
                                                    let _e2861_ = phi_6677_;
                                                    let _e2863_ = phi_6679_;
                                                    let _e2865_ = phi_6681_;
                                                    phi_6667_ = _e2853_;
                                                    phi_6670_ = _e2855_;
                                                    phi_6672_ = _e2857_;
                                                    phi_6674_ = _e2859_;
                                                    phi_6676_ = _e2861_;
                                                    phi_6678_ = _e2863_;
                                                    phi_6680_ = _e2865_;
                                                    phi_34136_ = _e2381_;
                                                    if !(_e2817_) {
                                                        break;
                                                    }
                                                }
                                                let _e2868_ = phi_34136_;
                                                phi_34186_ = _e2868_;
                                                if _e2868_ {
                                                    break;
                                                }
                                                if _e2779_ {
                                                    phi_6772_ = _e2764_;
                                                    phi_6773_ = _e2761_;
                                                } else {
                                                    let _e2870_ = ((_e197_ - 1u) & 127u);
                                                    let _e2871_ = (_e2766_ + _e2870_);
                                                    if (_e2871_ < 1536u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    let _e2874_ = scan_scratch[_e2871_];
                                                    let _e2875_ = (_e2799_ + _e2870_);
                                                    if (_e2875_ < 1536u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    let _e2878_ = scan_scratch[_e2875_];
                                                    phi_6772_ = _e2878_;
                                                    phi_6773_ = _e2874_;
                                                }
                                                let _e2880_ = phi_6772_;
                                                let _e2882_ = phi_6773_;
                                                if _e2357_ {
                                                    if (_e2356_ <= 128u) {
                                                        phi_6783_ = (_e2356_ - 1u);
                                                    } else {
                                                        phi_6783_ = 127u;
                                                    }
                                                    let _e2886_ = phi_6783_;
                                                    let _e2887_ = (_e2766_ + _e2886_);
                                                    if (_e2887_ < 1536u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    let _e2890_ = scan_scratch[_e2887_];
                                                    let _e2891_ = (_e2799_ + _e2886_);
                                                    if (_e2891_ < 1536u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    let _e2894_ = scan_scratch[_e2891_];
                                                    phi_6802_ = array<f32, 2>(_e2890_, _e2894_);
                                                } else {
                                                    phi_6802_ = array<f32, 2>(_e2761_, _e2764_);
                                                }
                                                let _e2897_ = phi_6802_;
                                                workgroupBarrier();
                                                let _e2901_ = ((_e2756_ * _e2882_) + (_e2757_ * (_e2492_ - _e2880_)));
                                                let _e2904_ = (_e2901_ * _e2901_);
                                                let _e2908_ = (_e2727_ + (select(0f, _e2473_, (_e2473_ > 0f)) * select(64f, _e2904_, (_e2904_ < 64f))));
                                                let _e2911_ = (1f + (_e2725_ * (_e2725_ + _e2908_)));
                                                let _e2914_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2911_)));
                                                let _e2918_ = (_e2914_ + (_e2914_ * (1f - (_e2911_ * _e2914_))));
                                                let _e2922_ = (_e2918_ + (_e2918_ * (1f - (_e2911_ * _e2918_))));
                                                let _e2923_ = (_e2725_ * _e2922_);
                                                let _e2924_ = (_e2725_ * _e2923_);
                                                if _e2358_ {
                                                    let _e2925_ = (_e2923_ + _e2923_);
                                                    let _e2926_ = (_e2924_ + _e2924_);
                                                    phi_6859_ = type_30_(((_e2922_ + _e2922_) - 1f), -(_e2925_), _e2925_, (1f - _e2926_), (_e2925_ * _e2492_), (_e2926_ * _e2492_));
                                                } else {
                                                    phi_6859_ = type_30_(1f, 0f, 0f, 1f, 0f, 0f);
                                                }
                                                let _e2935_ = phi_6859_;
                                                if (_e2495_ < 256u) {
                                                } else {
                                                    phi_34186_ = true;
                                                    break;
                                                }
                                                let _e2938_ = aux_scratch[_e2495_];
                                                if (_e2499_ < 256u) {
                                                } else {
                                                    phi_34186_ = true;
                                                    break;
                                                }
                                                let _e2941_ = aux_scratch[_e2499_];
                                                let _e2942_ = array<f32, 2>(_e2938_, _e2941_);
                                                let _e2943_ = select(0u, 768u, _e200_);
                                                let _e2944_ = (_e197_ & 127u);
                                                let _e2946_ = (_e2943_ + _e2944_);
                                                let _e2947_ = (_e2946_ < 1536u);
                                                if _e2947_ {
                                                } else {
                                                    phi_34186_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e2946_] = _e2935_.member;
                                                let _e2950_ = (_e2943_ + 128u);
                                                let _e2951_ = (_e2950_ + _e2944_);
                                                let _e2952_ = (_e2951_ < 1536u);
                                                if _e2952_ {
                                                } else {
                                                    phi_34186_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e2951_] = _e2935_.member_1_;
                                                let _e2955_ = (_e2943_ + 256u);
                                                let _e2956_ = (_e2955_ + _e2944_);
                                                let _e2957_ = (_e2956_ < 1536u);
                                                if _e2957_ {
                                                } else {
                                                    phi_34186_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e2956_] = _e2935_.member_2_;
                                                let _e2960_ = (_e2943_ + 384u);
                                                let _e2961_ = (_e2960_ + _e2944_);
                                                let _e2962_ = (_e2961_ < 1536u);
                                                if _e2962_ {
                                                } else {
                                                    phi_34186_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e2961_] = _e2935_.member_3_;
                                                let _e2965_ = (_e2943_ + 512u);
                                                let _e2966_ = (_e2965_ + _e2944_);
                                                let _e2967_ = (_e2966_ < 1536u);
                                                if _e2967_ {
                                                } else {
                                                    phi_34186_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e2966_] = _e2935_.member_4_;
                                                let _e2970_ = (_e2943_ + 640u);
                                                let _e2971_ = (_e2970_ + _e2944_);
                                                let _e2972_ = (_e2971_ < 1536u);
                                                if _e2972_ {
                                                } else {
                                                    phi_34186_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e2971_] = _e2935_.member_5_;
                                                workgroupBarrier();
                                                phi_6937_ = 1u;
                                                phi_6940_ = _e2935_;
                                                loop {
                                                    let _e2975_ = phi_6937_;
                                                    let _e2977_ = phi_6940_;
                                                    let _e2978_ = (_e2975_ < 128u);
                                                    if _e2978_ {
                                                        if (_e197_ >= _e2975_) {
                                                            let _e2981_ = ((_e197_ - _e2975_) & 127u);
                                                            let _e2982_ = (_e2943_ + _e2981_);
                                                            if (_e2982_ < 1536u) {
                                                            } else {
                                                                phi_34173_ = true;
                                                                break;
                                                            }
                                                            let _e2985_ = scan_scratch[_e2982_];
                                                            let _e2986_ = (_e2950_ + _e2981_);
                                                            if (_e2986_ < 1536u) {
                                                            } else {
                                                                phi_34173_ = true;
                                                                break;
                                                            }
                                                            let _e2989_ = scan_scratch[_e2986_];
                                                            let _e2990_ = (_e2955_ + _e2981_);
                                                            if (_e2990_ < 1536u) {
                                                            } else {
                                                                phi_34173_ = true;
                                                                break;
                                                            }
                                                            let _e2993_ = scan_scratch[_e2990_];
                                                            let _e2994_ = (_e2960_ + _e2981_);
                                                            if (_e2994_ < 1536u) {
                                                            } else {
                                                                phi_34173_ = true;
                                                                break;
                                                            }
                                                            let _e2997_ = scan_scratch[_e2994_];
                                                            let _e2998_ = (_e2965_ + _e2981_);
                                                            if (_e2998_ < 1536u) {
                                                            } else {
                                                                phi_34173_ = true;
                                                                break;
                                                            }
                                                            let _e3001_ = scan_scratch[_e2998_];
                                                            let _e3002_ = (_e2970_ + _e2981_);
                                                            if (_e3002_ < 1536u) {
                                                            } else {
                                                                phi_34173_ = true;
                                                                break;
                                                            }
                                                            let _e3005_ = scan_scratch[_e3002_];
                                                            phi_7042_ = type_30_(((_e2977_.member * _e2985_) + (_e2977_.member_1_ * _e2993_)), ((_e2977_.member * _e2989_) + (_e2977_.member_1_ * _e2997_)), ((_e2977_.member_2_ * _e2985_) + (_e2977_.member_3_ * _e2993_)), ((_e2977_.member_2_ * _e2989_) + (_e2977_.member_3_ * _e2997_)), (((_e2977_.member * _e3001_) + (_e2977_.member_1_ * _e3005_)) + _e2977_.member_4_), (((_e2977_.member_2_ * _e3001_) + (_e2977_.member_3_ * _e3005_)) + _e2977_.member_5_));
                                                        } else {
                                                            phi_7042_ = _e2977_;
                                                        }
                                                        let _e3034_ = phi_7042_;
                                                        workgroupBarrier();
                                                        if _e2947_ {
                                                        } else {
                                                            phi_34173_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e2946_] = _e3034_.member;
                                                        if _e2952_ {
                                                        } else {
                                                            phi_34173_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e2951_] = _e3034_.member_1_;
                                                        if _e2957_ {
                                                        } else {
                                                            phi_34173_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e2956_] = _e3034_.member_2_;
                                                        if _e2962_ {
                                                        } else {
                                                            phi_34173_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e2961_] = _e3034_.member_3_;
                                                        if _e2967_ {
                                                        } else {
                                                            phi_34173_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e2966_] = _e3034_.member_4_;
                                                        if _e2972_ {
                                                        } else {
                                                            phi_34173_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e2971_] = _e3034_.member_5_;
                                                        workgroupBarrier();
                                                        phi_6938_ = (_e2975_ << bitcast<u32>(1i));
                                                        phi_6941_ = _e3034_;
                                                    } else {
                                                        phi_6938_ = u32();
                                                        phi_6941_ = type_30_();
                                                    }
                                                    let _e3044_ = phi_6938_;
                                                    let _e3046_ = phi_6941_;
                                                    phi_6937_ = _e3044_;
                                                    phi_6940_ = _e3046_;
                                                    phi_34173_ = _e2868_;
                                                    if !(_e2978_) {
                                                        break;
                                                    }
                                                }
                                                let _e3049_ = phi_34173_;
                                                phi_34186_ = _e3049_;
                                                if _e3049_ {
                                                    break;
                                                }
                                                if _e2779_ {
                                                    phi_7166_ = _e2942_;
                                                } else {
                                                    let _e3051_ = ((_e197_ - 1u) & 127u);
                                                    let _e3052_ = (_e2943_ + _e3051_);
                                                    if (_e3052_ < 1536u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    let _e3055_ = scan_scratch[_e3052_];
                                                    let _e3056_ = (_e2950_ + _e3051_);
                                                    if (_e3056_ < 1536u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    let _e3059_ = scan_scratch[_e3056_];
                                                    let _e3060_ = (_e2955_ + _e3051_);
                                                    if (_e3060_ < 1536u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    let _e3063_ = scan_scratch[_e3060_];
                                                    let _e3064_ = (_e2960_ + _e3051_);
                                                    if (_e3064_ < 1536u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    let _e3067_ = scan_scratch[_e3064_];
                                                    let _e3068_ = (_e2965_ + _e3051_);
                                                    if (_e3068_ < 1536u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    let _e3071_ = scan_scratch[_e3068_];
                                                    let _e3072_ = (_e2970_ + _e3051_);
                                                    if (_e3072_ < 1536u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    let _e3075_ = scan_scratch[_e3072_];
                                                    phi_7166_ = array<f32, 2>((((_e3055_ * _e2938_) + (_e3059_ * _e2941_)) + _e3071_), (((_e3063_ * _e2938_) + (_e3067_ * _e2941_)) + _e3075_));
                                                }
                                                let _e3086_ = phi_7166_;
                                                if _e2357_ {
                                                    if (_e2356_ <= 128u) {
                                                        phi_7178_ = (_e2356_ - 1u);
                                                    } else {
                                                        phi_7178_ = 127u;
                                                    }
                                                    let _e3092_ = phi_7178_;
                                                    let _e3093_ = (_e3092_ & 127u);
                                                    let _e3094_ = (_e2943_ + _e3093_);
                                                    if (_e3094_ < 1536u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    let _e3097_ = scan_scratch[_e3094_];
                                                    let _e3098_ = (_e2950_ + _e3093_);
                                                    if (_e3098_ < 1536u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    let _e3101_ = scan_scratch[_e3098_];
                                                    let _e3102_ = (_e2955_ + _e3093_);
                                                    if (_e3102_ < 1536u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    let _e3105_ = scan_scratch[_e3102_];
                                                    let _e3106_ = (_e2960_ + _e3093_);
                                                    if (_e3106_ < 1536u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    let _e3109_ = scan_scratch[_e3106_];
                                                    let _e3110_ = (_e2965_ + _e3093_);
                                                    if (_e3110_ < 1536u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    let _e3113_ = scan_scratch[_e3110_];
                                                    let _e3114_ = (_e2970_ + _e3093_);
                                                    if (_e3114_ < 1536u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    let _e3117_ = scan_scratch[_e3114_];
                                                    phi_7242_ = array<f32, 2>((((_e3097_ * _e2938_) + (_e3101_ * _e2941_)) + _e3113_), (((_e3105_ * _e2938_) + (_e3109_ * _e2941_)) + _e3117_));
                                                } else {
                                                    phi_7242_ = _e2942_;
                                                }
                                                let _e3128_ = phi_7242_;
                                                workgroupBarrier();
                                                if _e2358_ {
                                                    let _e3130_ = (_e2492_ - _e3086_[1]);
                                                    let _e3132_ = ((_e2922_ * _e3086_[0]) + (_e2923_ * _e3130_));
                                                    let _e3144_ = select(0u, 2u, _e200_);
                                                    let _e3145_ = (_e2398_.member_1_ * 4u);
                                                    let _e3148_ = (((_e3145_ + _e3144_) * 128u) + _e2944_);
                                                    if (_e3148_ < 2048u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    lane_buf[_e3148_] = (((((_e3086_[1] + (_e2923_ * _e3086_[0])) + (_e2924_ * _e3130_)) * _e2445_) + (_e3132_ * (_e2452_ + (_e2459_ * _e2908_)))) + (_e2492_ * _e2466_));
                                                    let _e3154_ = (((_e3145_ + (_e3144_ + 1u)) * 128u) + _e2944_);
                                                    if (_e3154_ < 2048u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    lane_buf[_e3154_] = _e3132_;
                                                }
                                                if _e1779_ {
                                                    let _e3158_ = bitcast<u32>(_e3128_[0]);
                                                    let _e3159_ = (_e3158_ & 2139095040u);
                                                    if (_e3159_ == 2139095040u) {
                                                        phi_7324_ = true;
                                                    } else {
                                                        phi_7324_ = (_e3159_ == 0u);
                                                    }
                                                    let _e3163_ = phi_7324_;
                                                    if (_e2398_.member_1_ < 256u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    aux_scratch[_e2398_.member_1_] = bitcast<f32>(select(_e3158_, 0u, _e3163_));
                                                    let _e3169_ = bitcast<u32>(_e3128_[1]);
                                                    let _e3170_ = (_e3169_ & 2139095040u);
                                                    if (_e3170_ == 2139095040u) {
                                                        phi_7347_ = true;
                                                    } else {
                                                        phi_7347_ = (_e3170_ == 0u);
                                                    }
                                                    let _e3174_ = phi_7347_;
                                                    let _e3177_ = (4u + _e2398_.member_1_);
                                                    if (_e3177_ < 256u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    aux_scratch[_e3177_] = bitcast<f32>(select(_e3169_, 0u, _e3174_));
                                                    let _e3181_ = bitcast<u32>(_e2897_[0]);
                                                    let _e3182_ = (_e3181_ & 2139095040u);
                                                    if (_e3182_ == 2139095040u) {
                                                        phi_7371_ = true;
                                                    } else {
                                                        phi_7371_ = (_e3182_ == 0u);
                                                    }
                                                    let _e3186_ = phi_7371_;
                                                    let _e3189_ = (32u + _e2398_.member_1_);
                                                    if (_e3189_ < 256u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    aux_scratch[_e3189_] = bitcast<f32>(select(_e3181_, 0u, _e3186_));
                                                    let _e3193_ = bitcast<u32>(_e2897_[1]);
                                                    let _e3194_ = (_e3193_ & 2139095040u);
                                                    if (_e3194_ == 2139095040u) {
                                                        phi_7395_ = true;
                                                    } else {
                                                        phi_7395_ = (_e3194_ == 0u);
                                                    }
                                                    let _e3198_ = phi_7395_;
                                                    let _e3201_ = (36u + _e2398_.member_1_);
                                                    if (_e3201_ < 256u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    aux_scratch[_e3201_] = bitcast<f32>(select(_e3193_, 0u, _e3198_));
                                                }
                                                if (_e196_ == 128u) {
                                                    let _e3206_ = bitcast<u32>(_e3128_[0]);
                                                    let _e3207_ = (_e3206_ & 2139095040u);
                                                    if (_e3207_ == 2139095040u) {
                                                        phi_7423_ = true;
                                                    } else {
                                                        phi_7423_ = (_e3207_ == 0u);
                                                    }
                                                    let _e3211_ = phi_7423_;
                                                    let _e3214_ = (8u + _e2398_.member_1_);
                                                    if (_e3214_ < 256u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    aux_scratch[_e3214_] = bitcast<f32>(select(_e3206_, 0u, _e3211_));
                                                    let _e3218_ = bitcast<u32>(_e3128_[1]);
                                                    let _e3219_ = (_e3218_ & 2139095040u);
                                                    if (_e3219_ == 2139095040u) {
                                                        phi_7447_ = true;
                                                    } else {
                                                        phi_7447_ = (_e3219_ == 0u);
                                                    }
                                                    let _e3223_ = phi_7447_;
                                                    let _e3226_ = (12u + _e2398_.member_1_);
                                                    if (_e3226_ < 256u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    aux_scratch[_e3226_] = bitcast<f32>(select(_e3218_, 0u, _e3223_));
                                                    let _e3230_ = bitcast<u32>(_e2897_[0]);
                                                    let _e3231_ = (_e3230_ & 2139095040u);
                                                    if (_e3231_ == 2139095040u) {
                                                        phi_7471_ = true;
                                                    } else {
                                                        phi_7471_ = (_e3231_ == 0u);
                                                    }
                                                    let _e3235_ = phi_7471_;
                                                    let _e3238_ = (40u + _e2398_.member_1_);
                                                    if (_e3238_ < 256u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    aux_scratch[_e3238_] = bitcast<f32>(select(_e3230_, 0u, _e3235_));
                                                    let _e3242_ = bitcast<u32>(_e2897_[1]);
                                                    let _e3243_ = (_e3242_ & 2139095040u);
                                                    if (_e3243_ == 2139095040u) {
                                                        phi_7495_ = true;
                                                    } else {
                                                        phi_7495_ = (_e3243_ == 0u);
                                                    }
                                                    let _e3247_ = phi_7495_;
                                                    let _e3250_ = (44u + _e2398_.member_1_);
                                                    if (_e3250_ < 256u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    aux_scratch[_e3250_] = bitcast<f32>(select(_e3242_, 0u, _e3247_));
                                                }
                                                workgroupBarrier();
                                                phi_34188_ = _e3049_;
                                            } else {
                                                if (_e2495_ < 256u) {
                                                } else {
                                                    phi_34186_ = true;
                                                    break;
                                                }
                                                let _e2504_ = aux_scratch[_e2495_];
                                                if (_e2499_ < 256u) {
                                                } else {
                                                    phi_34186_ = true;
                                                    break;
                                                }
                                                let _e2507_ = aux_scratch[_e2499_];
                                                let _e2509_ = select(0u, 256u, _e200_);
                                                let _e2510_ = (_e2431_ + _e2431_);
                                                let _e2511_ = (_e2438_ + _e2438_);
                                                let _e2513_ = ((_e2424_ + _e2424_) - 1f);
                                                let _e2514_ = -(_e2510_);
                                                let _e2515_ = (1f - _e2511_);
                                                if _e2358_ {
                                                    phi_7584_ = (_e2510_ * _e2492_);
                                                } else {
                                                    phi_7584_ = 0f;
                                                }
                                                let _e2518_ = phi_7584_;
                                                if _e2358_ {
                                                    phi_7589_ = (_e2511_ * _e2492_);
                                                } else {
                                                    phi_7589_ = 0f;
                                                }
                                                let _e2521_ = phi_7589_;
                                                let _e2522_ = (_e197_ == 0u);
                                                if _e2522_ {
                                                    if _e2357_ {
                                                        phi_7606_ = (_e2521_ + ((_e2510_ * _e2504_) + (_e2515_ * _e2507_)));
                                                        phi_7607_ = (_e2518_ + ((_e2513_ * _e2504_) + (_e2514_ * _e2507_)));
                                                    } else {
                                                        phi_7606_ = _e2521_;
                                                        phi_7607_ = _e2518_;
                                                    }
                                                    let _e2532_ = phi_7606_;
                                                    let _e2534_ = phi_7607_;
                                                    phi_7608_ = _e2532_;
                                                    phi_7609_ = _e2534_;
                                                } else {
                                                    phi_7608_ = _e2521_;
                                                    phi_7609_ = _e2518_;
                                                }
                                                let _e2536_ = phi_7608_;
                                                let _e2538_ = phi_7609_;
                                                let _e2539_ = (_e2509_ + _e197_);
                                                let _e2540_ = (_e2539_ < 1536u);
                                                if _e2540_ {
                                                } else {
                                                    phi_34186_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e2539_] = _e2538_;
                                                let _e2542_ = (_e2509_ + 128u);
                                                let _e2543_ = (_e2542_ + _e197_);
                                                let _e2544_ = (_e2543_ < 1536u);
                                                if _e2544_ {
                                                } else {
                                                    phi_34186_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e2543_] = _e2536_;
                                                workgroupBarrier();
                                                phi_7626_ = _e2515_;
                                                phi_7629_ = _e2510_;
                                                phi_7631_ = _e2514_;
                                                phi_7633_ = _e2513_;
                                                phi_7635_ = 1u;
                                                phi_7637_ = _e2536_;
                                                phi_7639_ = _e2538_;
                                                loop {
                                                    let _e2547_ = phi_7626_;
                                                    let _e2549_ = phi_7629_;
                                                    let _e2551_ = phi_7631_;
                                                    let _e2553_ = phi_7633_;
                                                    let _e2555_ = phi_7635_;
                                                    let _e2557_ = phi_7637_;
                                                    let _e2559_ = phi_7639_;
                                                    let _e2560_ = (_e2555_ < 128u);
                                                    if _e2560_ {
                                                        if (_e197_ >= _e2555_) {
                                                            let _e2563_ = ((_e197_ - _e2555_) & 127u);
                                                            let _e2564_ = (_e2509_ + _e2563_);
                                                            if (_e2564_ < 1536u) {
                                                            } else {
                                                                phi_33984_ = true;
                                                                break;
                                                            }
                                                            let _e2567_ = scan_scratch[_e2564_];
                                                            let _e2568_ = (_e2542_ + _e2563_);
                                                            if (_e2568_ < 1536u) {
                                                            } else {
                                                                phi_33984_ = true;
                                                                break;
                                                            }
                                                            let _e2571_ = scan_scratch[_e2568_];
                                                            phi_7678_ = (((_e2549_ * _e2567_) + (_e2547_ * _e2571_)) + _e2557_);
                                                            phi_7679_ = (((_e2553_ * _e2567_) + (_e2551_ * _e2571_)) + _e2559_);
                                                        } else {
                                                            phi_7678_ = _e2557_;
                                                            phi_7679_ = _e2559_;
                                                        }
                                                        let _e2581_ = phi_7678_;
                                                        let _e2583_ = phi_7679_;
                                                        workgroupBarrier();
                                                        if _e2540_ {
                                                        } else {
                                                            phi_33984_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e2539_] = _e2583_;
                                                        if _e2544_ {
                                                        } else {
                                                            phi_33984_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e2543_] = _e2581_;
                                                        let _e2587_ = (_e2553_ + _e2547_);
                                                        workgroupBarrier();
                                                        phi_7627_ = ((_e2549_ * _e2551_) + (_e2547_ * _e2547_));
                                                        phi_7630_ = (_e2549_ * _e2587_);
                                                        phi_7632_ = (_e2551_ * _e2587_);
                                                        phi_7634_ = ((_e2553_ * _e2553_) + (_e2551_ * _e2549_));
                                                        phi_7636_ = (_e2555_ << bitcast<u32>(1i));
                                                        phi_7638_ = _e2581_;
                                                        phi_7640_ = _e2583_;
                                                    } else {
                                                        phi_7627_ = f32();
                                                        phi_7630_ = f32();
                                                        phi_7632_ = f32();
                                                        phi_7634_ = f32();
                                                        phi_7636_ = u32();
                                                        phi_7638_ = f32();
                                                        phi_7640_ = f32();
                                                    }
                                                    let _e2596_ = phi_7627_;
                                                    let _e2598_ = phi_7630_;
                                                    let _e2600_ = phi_7632_;
                                                    let _e2602_ = phi_7634_;
                                                    let _e2604_ = phi_7636_;
                                                    let _e2606_ = phi_7638_;
                                                    let _e2608_ = phi_7640_;
                                                    phi_7626_ = _e2596_;
                                                    phi_7629_ = _e2598_;
                                                    phi_7631_ = _e2600_;
                                                    phi_7633_ = _e2602_;
                                                    phi_7635_ = _e2604_;
                                                    phi_7637_ = _e2606_;
                                                    phi_7639_ = _e2608_;
                                                    phi_33984_ = _e2381_;
                                                    if !(_e2560_) {
                                                        break;
                                                    }
                                                }
                                                let _e2611_ = phi_33984_;
                                                phi_34186_ = _e2611_;
                                                if _e2611_ {
                                                    break;
                                                }
                                                if _e2522_ {
                                                    phi_7731_ = _e2507_;
                                                    phi_7732_ = _e2504_;
                                                } else {
                                                    let _e2613_ = ((_e197_ - 1u) & 127u);
                                                    let _e2614_ = (_e2509_ + _e2613_);
                                                    if (_e2614_ < 1536u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    let _e2617_ = scan_scratch[_e2614_];
                                                    let _e2618_ = (_e2542_ + _e2613_);
                                                    if (_e2618_ < 1536u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    let _e2621_ = scan_scratch[_e2618_];
                                                    phi_7731_ = _e2621_;
                                                    phi_7732_ = _e2617_;
                                                }
                                                let _e2623_ = phi_7731_;
                                                let _e2625_ = phi_7732_;
                                                if _e2357_ {
                                                    if (_e2356_ <= 128u) {
                                                        phi_7742_ = (_e2356_ - 1u);
                                                    } else {
                                                        phi_7742_ = 127u;
                                                    }
                                                    let _e2629_ = phi_7742_;
                                                    let _e2630_ = (_e2509_ + _e2629_);
                                                    if (_e2630_ < 1536u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    let _e2633_ = scan_scratch[_e2630_];
                                                    let _e2634_ = (_e2542_ + _e2629_);
                                                    if (_e2634_ < 1536u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    let _e2637_ = scan_scratch[_e2634_];
                                                    phi_7761_ = array<f32, 2>(_e2633_, _e2637_);
                                                } else {
                                                    phi_7761_ = array<f32, 2>(_e2504_, _e2507_);
                                                }
                                                let _e2640_ = phi_7761_;
                                                workgroupBarrier();
                                                if _e2358_ {
                                                    let _e2641_ = (_e2492_ - _e2623_);
                                                    let _e2644_ = ((_e2424_ * _e2625_) + (_e2431_ * _e2641_));
                                                    let _e2654_ = select(0u, 2u, _e200_);
                                                    let _e2655_ = (_e2398_.member_1_ * 4u);
                                                    let _e2658_ = (_e197_ & 127u);
                                                    let _e2659_ = (((_e2655_ + _e2654_) * 128u) + _e2658_);
                                                    if (_e2659_ < 2048u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    lane_buf[_e2659_] = (((((_e2623_ + (_e2431_ * _e2625_)) + (_e2438_ * _e2641_)) * _e2445_) + (_e2644_ * (_e2452_ + (_e2459_ * _e2410_)))) + (_e2492_ * _e2466_));
                                                    let _e2665_ = (((_e2655_ + (_e2654_ + 1u)) * 128u) + _e2658_);
                                                    if (_e2665_ < 2048u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    lane_buf[_e2665_] = _e2644_;
                                                }
                                                if _e1779_ {
                                                    let _e2669_ = bitcast<u32>(_e2640_[0]);
                                                    let _e2670_ = (_e2669_ & 2139095040u);
                                                    if (_e2670_ == 2139095040u) {
                                                        phi_8005_ = true;
                                                    } else {
                                                        phi_8005_ = (_e2670_ == 0u);
                                                    }
                                                    let _e2674_ = phi_8005_;
                                                    if (_e2398_.member_1_ < 256u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    aux_scratch[_e2398_.member_1_] = bitcast<f32>(select(_e2669_, 0u, _e2674_));
                                                    let _e2680_ = bitcast<u32>(_e2640_[1]);
                                                    let _e2681_ = (_e2680_ & 2139095040u);
                                                    if (_e2681_ == 2139095040u) {
                                                        phi_8028_ = true;
                                                    } else {
                                                        phi_8028_ = (_e2681_ == 0u);
                                                    }
                                                    let _e2685_ = phi_8028_;
                                                    let _e2688_ = (4u + _e2398_.member_1_);
                                                    if (_e2688_ < 256u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    aux_scratch[_e2688_] = bitcast<f32>(select(_e2680_, 0u, _e2685_));
                                                }
                                                if (_e196_ == 128u) {
                                                    let _e2693_ = bitcast<u32>(_e2640_[0]);
                                                    let _e2694_ = (_e2693_ & 2139095040u);
                                                    if (_e2694_ == 2139095040u) {
                                                        phi_8056_ = true;
                                                    } else {
                                                        phi_8056_ = (_e2694_ == 0u);
                                                    }
                                                    let _e2698_ = phi_8056_;
                                                    let _e2701_ = (8u + _e2398_.member_1_);
                                                    if (_e2701_ < 256u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    aux_scratch[_e2701_] = bitcast<f32>(select(_e2693_, 0u, _e2698_));
                                                    let _e2705_ = bitcast<u32>(_e2640_[1]);
                                                    let _e2706_ = (_e2705_ & 2139095040u);
                                                    if (_e2706_ == 2139095040u) {
                                                        phi_8080_ = true;
                                                    } else {
                                                        phi_8080_ = (_e2706_ == 0u);
                                                    }
                                                    let _e2710_ = phi_8080_;
                                                    let _e2713_ = (12u + _e2398_.member_1_);
                                                    if (_e2713_ < 256u) {
                                                    } else {
                                                        phi_34186_ = true;
                                                        break;
                                                    }
                                                    aux_scratch[_e2713_] = bitcast<f32>(select(_e2705_, 0u, _e2710_));
                                                }
                                                workgroupBarrier();
                                                phi_34188_ = _e2611_;
                                            }
                                            let _e3254_ = phi_34188_;
                                            phi_34187_ = _e3254_;
                                        } else {
                                            phi_34187_ = _e2381_;
                                        }
                                        let _e3256_ = phi_34187_;
                                        phi_34005_ = _e3256_;
                                        phi_5408_ = _e2396_;
                                        phi_34186_ = _e3256_;
                                        if !(_e2402_) {
                                            break;
                                        }
                                    }
                                    let _e3259_ = phi_34186_;
                                    phi_36224_ = _e3259_;
                                    if _e3259_ {
                                        break;
                                    }
                                    phi_34253_ = _e3259_;
                                    phi_8095_ = type_15_(0u, 4u);
                                    loop {
                                        let _e3261_ = phi_34253_;
                                        let _e3263_ = phi_8095_;
                                        if (_e3263_.member < _e3263_.member_1_) {
                                            phi_8096_ = type_15_((_e3263_.member + 1u), _e3263_.member_1_);
                                            phi_8119_ = type_15_(1u, _e3263_.member);
                                        } else {
                                            phi_8096_ = _e3263_;
                                            phi_8119_ = type_15_(0u, u32());
                                        }
                                        let _e3276_ = phi_8096_;
                                        let _e3278_ = phi_8119_;
                                        let _e3282_ = (bitcast<i32>(_e3278_.member) != 0i);
                                        if _e3282_ {
                                            let _e3283_ = (_e3278_.member_1_ & 3u);
                                            switch bitcast<i32>(_e3283_) {
                                                case 0: {
                                                    phi_8143_ = _e437_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_8143_ = _e437_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_8143_ = _e437_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_8143_ = _e437_.w;
                                                    break;
                                                }
                                            }
                                            let _e3290_ = phi_8143_;
                                            switch bitcast<i32>(_e3283_) {
                                                case 0: {
                                                    phi_8154_ = _e395_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_8154_ = _e395_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_8154_ = _e395_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_8154_ = _e395_.w;
                                                    break;
                                                }
                                            }
                                            let _e3297_ = phi_8154_;
                                            switch bitcast<i32>(_e3283_) {
                                                case 0: {
                                                    phi_8165_ = _e402_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_8165_ = _e402_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_8165_ = _e402_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_8165_ = _e402_.w;
                                                    break;
                                                }
                                            }
                                            let _e3304_ = phi_8165_;
                                            switch bitcast<i32>(_e3283_) {
                                                case 0: {
                                                    phi_8176_ = _e409_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_8176_ = _e409_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_8176_ = _e409_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_8176_ = _e409_.w;
                                                    break;
                                                }
                                            }
                                            let _e3311_ = phi_8176_;
                                            switch bitcast<i32>(_e3283_) {
                                                case 0: {
                                                    phi_8187_ = _e416_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_8187_ = _e416_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_8187_ = _e416_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_8187_ = _e416_.w;
                                                    break;
                                                }
                                            }
                                            let _e3318_ = phi_8187_;
                                            switch bitcast<i32>(_e3283_) {
                                                case 0: {
                                                    phi_8198_ = _e423_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_8198_ = _e423_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_8198_ = _e423_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_8198_ = _e423_.w;
                                                    break;
                                                }
                                            }
                                            let _e3325_ = phi_8198_;
                                            let _e3326_ = bitcast<u32>(_e3297_);
                                            let _e3327_ = (_e3326_ & 2139095040u);
                                            if (_e3327_ != 2139095040u) {
                                                if (_e3297_ <= 0f) {
                                                    phi_8382_ = 0f;
                                                } else {
                                                    if (_e3297_ >= 0.999995f) {
                                                        phi_8381_ = 0.999995f;
                                                    } else {
                                                        if (_e3327_ == 2139095040u) {
                                                            phi_8375_ = true;
                                                        } else {
                                                            phi_8375_ = (_e3327_ == 0u);
                                                        }
                                                        let _e3336_ = phi_8375_;
                                                        phi_8381_ = bitcast<f32>(select(_e3326_, 0u, _e3336_));
                                                    }
                                                    let _e3340_ = phi_8381_;
                                                    phi_8382_ = _e3340_;
                                                }
                                                let _e3342_ = phi_8382_;
                                                phi_8389_ = _e3342_;
                                            } else {
                                                phi_8389_ = select(0f, 0.999995f, (_e3326_ == 2139095040u));
                                            }
                                            let _e3344_ = phi_8389_;
                                            let _e3345_ = bitcast<u32>(_e3304_);
                                            let _e3346_ = (_e3345_ & 2139095040u);
                                            if (_e3346_ != 2139095040u) {
                                                if (_e3304_ <= 0f) {
                                                    phi_8421_ = 0f;
                                                } else {
                                                    if (_e3304_ >= 1f) {
                                                        phi_8420_ = 1f;
                                                    } else {
                                                        if (_e3346_ == 2139095040u) {
                                                            phi_8414_ = true;
                                                        } else {
                                                            phi_8414_ = (_e3346_ == 0u);
                                                        }
                                                        let _e3355_ = phi_8414_;
                                                        phi_8420_ = bitcast<f32>(select(_e3345_, 0u, _e3355_));
                                                    }
                                                    let _e3359_ = phi_8420_;
                                                    phi_8421_ = _e3359_;
                                                }
                                                let _e3361_ = phi_8421_;
                                                phi_8428_ = _e3361_;
                                            } else {
                                                phi_8428_ = select(0f, 1f, (_e3345_ == 2139095040u));
                                            }
                                            let _e3363_ = phi_8428_;
                                            let _e3364_ = bitcast<u32>(_e3311_);
                                            let _e3365_ = (_e3364_ & 2139095040u);
                                            if (_e3365_ != 2139095040u) {
                                                if (_e3311_ <= 0f) {
                                                    phi_8460_ = 0f;
                                                } else {
                                                    if (_e3311_ >= 1f) {
                                                        phi_8459_ = 1f;
                                                    } else {
                                                        if (_e3365_ == 2139095040u) {
                                                            phi_8453_ = true;
                                                        } else {
                                                            phi_8453_ = (_e3365_ == 0u);
                                                        }
                                                        let _e3374_ = phi_8453_;
                                                        phi_8459_ = bitcast<f32>(select(_e3364_, 0u, _e3374_));
                                                    }
                                                    let _e3378_ = phi_8459_;
                                                    phi_8460_ = _e3378_;
                                                }
                                                let _e3380_ = phi_8460_;
                                                phi_8467_ = _e3380_;
                                            } else {
                                                phi_8467_ = select(0f, 1f, (_e3364_ == 2139095040u));
                                            }
                                            let _e3382_ = phi_8467_;
                                            let _e3383_ = bitcast<u32>(_e3318_);
                                            let _e3384_ = (_e3383_ & 2139095040u);
                                            if (_e3384_ != 2139095040u) {
                                                if (_e3318_ <= 0f) {
                                                    phi_8499_ = 0f;
                                                } else {
                                                    if (_e3318_ >= 64f) {
                                                        phi_8498_ = 64f;
                                                    } else {
                                                        if (_e3384_ == 2139095040u) {
                                                            phi_8492_ = true;
                                                        } else {
                                                            phi_8492_ = (_e3384_ == 0u);
                                                        }
                                                        let _e3393_ = phi_8492_;
                                                        phi_8498_ = bitcast<f32>(select(_e3383_, 0u, _e3393_));
                                                    }
                                                    let _e3397_ = phi_8498_;
                                                    phi_8499_ = _e3397_;
                                                }
                                                let _e3399_ = phi_8499_;
                                                phi_8506_ = _e3399_;
                                            } else {
                                                phi_8506_ = select(0f, 64f, (_e3383_ == 2139095040u));
                                            }
                                            let _e3401_ = phi_8506_;
                                            let _e3402_ = bitcast<u32>(_e3325_);
                                            let _e3403_ = (_e3402_ & 2139095040u);
                                            if (_e3403_ != 2139095040u) {
                                                if (_e3325_ <= 0f) {
                                                    phi_8538_ = 0f;
                                                } else {
                                                    if (_e3325_ >= 1f) {
                                                        phi_8537_ = 1f;
                                                    } else {
                                                        if (_e3403_ == 2139095040u) {
                                                            phi_8531_ = true;
                                                        } else {
                                                            phi_8531_ = (_e3403_ == 0u);
                                                        }
                                                        let _e3412_ = phi_8531_;
                                                        phi_8537_ = bitcast<f32>(select(_e3402_, 0u, _e3412_));
                                                    }
                                                    let _e3416_ = phi_8537_;
                                                    phi_8538_ = _e3416_;
                                                }
                                                let _e3418_ = phi_8538_;
                                                phi_8545_ = _e3418_;
                                            } else {
                                                phi_8545_ = select(0f, 1f, (_e3402_ == 2139095040u));
                                            }
                                            let _e3420_ = phi_8545_;
                                            switch bitcast<i32>(_e3283_) {
                                                case 0: {
                                                    phi_8647_ = _e451_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_8647_ = _e451_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_8647_ = _e451_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_8647_ = _e451_.w;
                                                    break;
                                                }
                                            }
                                            let _e3428_ = phi_8647_;
                                            if (_e3382_ == 0f) {
                                                phi_9147_ = true;
                                            } else {
                                                phi_9147_ = (_e3420_ >= 1f);
                                            }
                                            let _e3432_ = phi_9147_;
                                            if _e3432_ {
                                                let _e3433_ = select(0u, 2u, _e200_);
                                                let _e3434_ = (_e3433_ + 1u);
                                                if _e2358_ {
                                                    let _e3435_ = (_e3278_.member_1_ * 4u);
                                                    let _e3438_ = (_e197_ & 127u);
                                                    let _e3439_ = (((_e3435_ + _e3433_) * 128u) + _e3438_);
                                                    if (_e3439_ < 2048u) {
                                                    } else {
                                                        phi_34331_ = true;
                                                        break;
                                                    }
                                                    let _e3442_ = lane_buf[_e3439_];
                                                    let _e3445_ = (((_e3435_ + _e3434_) * 128u) + _e3438_);
                                                    if (_e3445_ < 2048u) {
                                                    } else {
                                                        phi_34331_ = true;
                                                        break;
                                                    }
                                                    let _e3448_ = lane_buf[_e3445_];
                                                    let _e3450_ = bitcast<u32>(_e3448_);
                                                    let _e3451_ = (_e3450_ & 2139095040u);
                                                    if (_e3451_ == 2139095040u) {
                                                        phi_9194_ = true;
                                                    } else {
                                                        phi_9194_ = (_e3451_ == 0u);
                                                    }
                                                    let _e3455_ = phi_9194_;
                                                    let _e3459_ = bitcast<u32>(((_e3290_ + _e3290_) * bitcast<f32>(select(_e3450_, 0u, _e3455_))));
                                                    let _e3460_ = (_e3459_ & 2139095040u);
                                                    if (_e3460_ == 2139095040u) {
                                                        phi_9211_ = true;
                                                    } else {
                                                        phi_9211_ = (_e3460_ == 0u);
                                                    }
                                                    let _e3464_ = phi_9211_;
                                                    let _e3467_ = abs(bitcast<f32>(select(_e3459_, 0u, _e3464_)));
                                                    if (_e3467_ != _e3467_) {
                                                        phi_23734_ = true;
                                                    } else {
                                                        phi_23734_ = (1000000000000000000f <= _e3467_);
                                                    }
                                                    let _e3471_ = phi_23734_;
                                                    if (_e3401_ <= 0f) {
                                                        phi_9224_ = 0f;
                                                    } else {
                                                        phi_9224_ = (_e3401_ * select(_e3467_, 1000000000000000000f, _e3471_));
                                                    }
                                                    let _e3476_ = phi_9224_;
                                                    if (_e3476_ <= 0f) {
                                                        phi_9241_ = 1f;
                                                    } else {
                                                        let _e3478_ = (1f + _e3476_);
                                                        let _e3481_ = bitcast<f32>((2129859011u - bitcast<u32>(_e3478_)));
                                                        let _e3485_ = (_e3481_ + (_e3481_ * (1f - (_e3478_ * _e3481_))));
                                                        phi_9241_ = (_e3485_ + (_e3485_ * (1f - (_e3478_ * _e3485_))));
                                                    }
                                                    let _e3491_ = phi_9241_;
                                                    let _e3493_ = (1f - (_e3363_ * _e3491_));
                                                    let _e3494_ = bitcast<u32>(_e3493_);
                                                    let _e3495_ = (_e3494_ & 2139095040u);
                                                    let _e3496_ = (_e3495_ == 2139095040u);
                                                    if _e3496_ {
                                                        if ((_e3494_ & 2147483647u) > 2139095040u) {
                                                            phi_9288_ = f32();
                                                            phi_9289_ = true;
                                                        } else {
                                                            let _e3511_ = ((_e3494_ & 2147483648u) == 0u);
                                                            if _e3511_ {
                                                                phi_9286_ = 1f;
                                                            } else {
                                                                phi_9286_ = f32();
                                                            }
                                                            let _e3513_ = phi_9286_;
                                                            phi_9288_ = _e3513_;
                                                            phi_9289_ = select(true, false, _e3511_);
                                                        }
                                                        let _e3516_ = phi_9288_;
                                                        let _e3518_ = phi_9289_;
                                                        phi_9368_ = select(_e3516_, 0f, _e3518_);
                                                    } else {
                                                        if (_e3493_ < 0f) {
                                                            phi_9367_ = 0f;
                                                        } else {
                                                            if (_e3493_ > 1f) {
                                                                phi_9366_ = 1f;
                                                            } else {
                                                                if _e3496_ {
                                                                    phi_9360_ = true;
                                                                } else {
                                                                    phi_9360_ = (_e3495_ == 0u);
                                                                }
                                                                let _e3501_ = phi_9360_;
                                                                phi_9366_ = bitcast<f32>(select(_e3494_, 0u, _e3501_));
                                                            }
                                                            let _e3505_ = phi_9366_;
                                                            phi_9367_ = _e3505_;
                                                        }
                                                        let _e3507_ = phi_9367_;
                                                        phi_9368_ = _e3507_;
                                                    }
                                                    let _e3521_ = phi_9368_;
                                                    let _e3522_ = bitcast<u32>((_e3428_ * _e3442_));
                                                    let _e3523_ = (_e3522_ & 2139095040u);
                                                    if (_e3523_ == 2139095040u) {
                                                        phi_9379_ = true;
                                                    } else {
                                                        phi_9379_ = (_e3523_ == 0u);
                                                    }
                                                    let _e3527_ = phi_9379_;
                                                    let _e3529_ = bitcast<f32>(select(_e3522_, 0u, _e3527_));
                                                    let _e3530_ = bitcast<u32>(_e3529_);
                                                    let _e3531_ = (_e3530_ & 2147483647u);
                                                    let _e3534_ = select(0f, _e3529_, (bitcast<f32>(_e3531_) <= 340282350000000000000000000000000000000f));
                                                    let _e3535_ = (_e3534_ * 499.99997f);
                                                    let _e3537_ = select(_e3535_, 0f, (_e3535_ < 0f));
                                                    let _e3539_ = select(_e3537_, 1f, (_e3537_ > 1f));
                                                    let _e3545_ = (_e3534_ - 0.002f);
                                                    if (_e3545_ != _e3545_) {
                                                        phi_23749_ = true;
                                                    } else {
                                                        phi_23749_ = (0f >= _e3545_);
                                                    }
                                                    let _e3549_ = phi_23749_;
                                                    let _e3551_ = ((0.001f * (((_e3539_ * _e3539_) * _e3539_) * (2f - _e3539_))) + select(_e3545_, 0f, _e3549_));
                                                    let _e3552_ = (_e3530_ & 2139095040u);
                                                    let _e3553_ = (_e3552_ == 2139095040u);
                                                    if _e3553_ {
                                                        if (_e3531_ > 2139095040u) {
                                                            phi_9461_ = f32();
                                                            phi_9462_ = true;
                                                        } else {
                                                            let _e3567_ = ((_e3530_ & 2147483648u) == 0u);
                                                            if _e3567_ {
                                                                phi_9459_ = 1f;
                                                            } else {
                                                                phi_9459_ = f32();
                                                            }
                                                            let _e3569_ = phi_9459_;
                                                            phi_9461_ = _e3569_;
                                                            phi_9462_ = select(true, false, _e3567_);
                                                        }
                                                        let _e3572_ = phi_9461_;
                                                        let _e3574_ = phi_9462_;
                                                        if _e3574_ {
                                                            phi_9482_ = -1f;
                                                        } else {
                                                            phi_9482_ = _e3572_;
                                                        }
                                                        let _e3576_ = phi_9482_;
                                                        phi_9541_ = _e3576_;
                                                    } else {
                                                        if (_e3529_ < -1f) {
                                                            phi_9540_ = -1f;
                                                        } else {
                                                            if (_e3529_ > 1f) {
                                                                phi_9539_ = 1f;
                                                            } else {
                                                                if _e3553_ {
                                                                    phi_9533_ = true;
                                                                } else {
                                                                    phi_9533_ = (_e3552_ == 0u);
                                                                }
                                                                let _e3558_ = phi_9533_;
                                                                phi_9539_ = bitcast<f32>(select(_e3530_, 0u, _e3558_));
                                                            }
                                                            let _e3562_ = phi_9539_;
                                                            phi_9540_ = _e3562_;
                                                        }
                                                        let _e3564_ = phi_9540_;
                                                        phi_9541_ = _e3564_;
                                                    }
                                                    let _e3578_ = phi_9541_;
                                                    if (_e3420_ <= 0f) {
                                                        phi_9554_ = _e3551_;
                                                    } else {
                                                        phi_9554_ = (((1f - _e3420_) * _e3551_) + (_e3420_ * (_e3578_ * (1f - (0.33333334f * (_e3578_ * _e3578_))))));
                                                    }
                                                    let _e3589_ = phi_9554_;
                                                    let _e3593_ = bitcast<u32>(((1f - (_e3420_ * _e3521_)) * _e3344_));
                                                    let _e3594_ = (_e3593_ & 2139095040u);
                                                    if (_e3594_ == 2139095040u) {
                                                        phi_9568_ = true;
                                                    } else {
                                                        phi_9568_ = (_e3594_ == 0u);
                                                    }
                                                    let _e3598_ = phi_9568_;
                                                    let _e3602_ = bitcast<u32>((_e3521_ * _e3589_));
                                                    let _e3603_ = (_e3602_ & 2139095040u);
                                                    if (_e3603_ == 2139095040u) {
                                                        phi_9585_ = true;
                                                    } else {
                                                        phi_9585_ = (_e3603_ == 0u);
                                                    }
                                                    let _e3607_ = phi_9585_;
                                                    phi_9593_ = type_29_(bitcast<f32>(select(_e3593_, 0u, _e3598_)), bitcast<f32>(select(_e3602_, 0u, _e3607_)));
                                                } else {
                                                    phi_9593_ = type_29_(1f, 0f);
                                                }
                                                let _e3612_ = phi_9593_;
                                                let _e3615_ = ((16u + select(0u, 4u, _e200_)) + _e3278_.member_1_);
                                                if (_e3615_ < 256u) {
                                                } else {
                                                    phi_34331_ = true;
                                                    break;
                                                }
                                                let _e3618_ = aux_scratch[_e3615_];
                                                let _e3621_ = select(0u, 256u, _e200_);
                                                let _e3622_ = (_e197_ & 127u);
                                                let _e3623_ = (_e3621_ + _e3622_);
                                                let _e3624_ = (_e3623_ < 1536u);
                                                if _e3624_ {
                                                } else {
                                                    phi_34331_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e3623_] = _e3612_.member;
                                                let _e3626_ = (_e3621_ + 128u);
                                                let _e3627_ = (_e3626_ + _e3622_);
                                                let _e3628_ = (_e3627_ < 1536u);
                                                if _e3628_ {
                                                } else {
                                                    phi_34331_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e3627_] = _e3612_.member_1_;
                                                workgroupBarrier();
                                                phi_9634_ = 1u;
                                                phi_9637_ = _e3612_;
                                                loop {
                                                    let _e3631_ = phi_9634_;
                                                    let _e3633_ = phi_9637_;
                                                    local_24_ = _e3633_;
                                                    local_25_ = _e3633_;
                                                    let _e3634_ = (_e3631_ < 128u);
                                                    if _e3634_ {
                                                        if (_e197_ >= _e3631_) {
                                                            let _e3637_ = ((_e197_ - _e3631_) & 127u);
                                                            let _e3638_ = (_e3621_ + _e3637_);
                                                            if (_e3638_ < 1536u) {
                                                            } else {
                                                                phi_34227_ = true;
                                                                break;
                                                            }
                                                            let _e3641_ = scan_scratch[_e3638_];
                                                            let _e3642_ = (_e3626_ + _e3637_);
                                                            if (_e3642_ < 1536u) {
                                                            } else {
                                                                phi_34227_ = true;
                                                                break;
                                                            }
                                                            let _e3645_ = scan_scratch[_e3642_];
                                                            phi_9677_ = type_29_((_e3633_.member * _e3641_), ((_e3633_.member * _e3645_) + _e3633_.member_1_));
                                                        } else {
                                                            phi_9677_ = _e3633_;
                                                        }
                                                        let _e3653_ = phi_9677_;
                                                        workgroupBarrier();
                                                        if _e3624_ {
                                                        } else {
                                                            phi_34227_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e3623_] = _e3653_.member;
                                                        if _e3628_ {
                                                        } else {
                                                            phi_34227_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e3627_] = _e3653_.member_1_;
                                                        workgroupBarrier();
                                                        phi_9635_ = (_e3631_ << bitcast<u32>(1i));
                                                        phi_9638_ = _e3653_;
                                                    } else {
                                                        phi_9635_ = u32();
                                                        phi_9638_ = type_29_();
                                                    }
                                                    let _e3659_ = phi_9635_;
                                                    let _e3661_ = phi_9638_;
                                                    phi_9634_ = _e3659_;
                                                    phi_9637_ = _e3661_;
                                                    phi_34227_ = _e3261_;
                                                    if !(_e3634_) {
                                                        break;
                                                    }
                                                }
                                                let _e3664_ = phi_34227_;
                                                phi_34331_ = _e3664_;
                                                if _e3664_ {
                                                    break;
                                                }
                                                let _e3666_ = local_24_;
                                                let _e3669_ = local_25_;
                                                if _e2357_ {
                                                    if (_e2356_ <= 128u) {
                                                        phi_9713_ = (_e2356_ - 1u);
                                                    } else {
                                                        phi_9713_ = 127u;
                                                    }
                                                    let _e3676_ = phi_9713_;
                                                    let _e3677_ = (_e3676_ & 127u);
                                                    let _e3678_ = (_e3621_ + _e3677_);
                                                    if (_e3678_ < 1536u) {
                                                    } else {
                                                        phi_34331_ = true;
                                                        break;
                                                    }
                                                    let _e3681_ = scan_scratch[_e3678_];
                                                    let _e3682_ = (_e3626_ + _e3677_);
                                                    if (_e3682_ < 1536u) {
                                                    } else {
                                                        phi_34331_ = true;
                                                        break;
                                                    }
                                                    let _e3685_ = scan_scratch[_e3682_];
                                                    phi_9734_ = ((_e3681_ * _e3618_) + _e3685_);
                                                } else {
                                                    phi_9734_ = _e3618_;
                                                }
                                                let _e3689_ = phi_9734_;
                                                workgroupBarrier();
                                                if _e2358_ {
                                                    let _e3690_ = bitcast<u32>(((_e3666_.member * _e3618_) + _e3669_.member_1_));
                                                    let _e3691_ = (_e3690_ & 2139095040u);
                                                    if (_e3691_ == 2139095040u) {
                                                        phi_9748_ = true;
                                                    } else {
                                                        phi_9748_ = (_e3691_ == 0u);
                                                    }
                                                    let _e3695_ = phi_9748_;
                                                    let _e3701_ = ((((_e3278_.member_1_ * 4u) + _e3434_) * 128u) + _e3622_);
                                                    if (_e3701_ < 2048u) {
                                                    } else {
                                                        phi_34331_ = true;
                                                        break;
                                                    }
                                                    lane_buf[_e3701_] = bitcast<f32>(select(_e3690_, 0u, _e3695_));
                                                }
                                                if _e1779_ {
                                                    let _e3704_ = bitcast<u32>(_e3689_);
                                                    let _e3705_ = (_e3704_ & 2139095040u);
                                                    if (_e3705_ == 2139095040u) {
                                                        phi_9779_ = true;
                                                    } else {
                                                        phi_9779_ = (_e3705_ == 0u);
                                                    }
                                                    let _e3709_ = phi_9779_;
                                                    let _e3712_ = (16u + _e3278_.member_1_);
                                                    if (_e3712_ < 256u) {
                                                    } else {
                                                        phi_34331_ = true;
                                                        break;
                                                    }
                                                    aux_scratch[_e3712_] = bitcast<f32>(select(_e3704_, 0u, _e3709_));
                                                }
                                                if (_e196_ == 128u) {
                                                    let _e3716_ = bitcast<u32>(_e3689_);
                                                    let _e3717_ = (_e3716_ & 2139095040u);
                                                    if (_e3717_ == 2139095040u) {
                                                        phi_9806_ = true;
                                                    } else {
                                                        phi_9806_ = (_e3717_ == 0u);
                                                    }
                                                    let _e3721_ = phi_9806_;
                                                    let _e3724_ = (20u + _e3278_.member_1_);
                                                    if (_e3724_ < 256u) {
                                                    } else {
                                                        phi_34331_ = true;
                                                        break;
                                                    }
                                                    aux_scratch[_e3724_] = bitcast<f32>(select(_e3716_, 0u, _e3721_));
                                                }
                                                workgroupBarrier();
                                                phi_34333_ = _e3664_;
                                            } else {
                                                phi_34333_ = _e3261_;
                                            }
                                            let _e3728_ = phi_34333_;
                                            phi_34332_ = _e3728_;
                                        } else {
                                            phi_34332_ = _e3261_;
                                        }
                                        let _e3730_ = phi_34332_;
                                        phi_34253_ = _e3730_;
                                        phi_8095_ = _e3276_;
                                        phi_34331_ = _e3730_;
                                        if !(_e3282_) {
                                            break;
                                        }
                                    }
                                    let _e3733_ = phi_34331_;
                                    phi_36224_ = _e3733_;
                                    if _e3733_ {
                                        break;
                                    }
                                    if _e236_ {
                                        phi_34478_ = _e3733_;
                                        phi_9824_ = type_15_(0u, 4u);
                                        loop {
                                            let _e4069_ = phi_34478_;
                                            let _e4071_ = phi_9824_;
                                            if (_e4071_.member < _e4071_.member_1_) {
                                                phi_9825_ = type_15_((_e4071_.member + 1u), _e4071_.member_1_);
                                                phi_9848_ = type_15_(1u, _e4071_.member);
                                            } else {
                                                phi_9825_ = _e4071_;
                                                phi_9848_ = type_15_(0u, u32());
                                            }
                                            let _e4084_ = phi_9825_;
                                            let _e4086_ = phi_9848_;
                                            let _e4090_ = (bitcast<i32>(_e4086_.member) != 0i);
                                            if _e4090_ {
                                                let _e4091_ = (_e4086_.member_1_ & 3u);
                                                switch bitcast<i32>(_e4091_) {
                                                    case 0: {
                                                        phi_9872_ = _e437_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_9872_ = _e437_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_9872_ = _e437_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_9872_ = _e437_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4098_ = phi_9872_;
                                                switch bitcast<i32>(_e4091_) {
                                                    case 0: {
                                                        phi_9883_ = _e395_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_9883_ = _e395_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_9883_ = _e395_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_9883_ = _e395_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4105_ = phi_9883_;
                                                switch bitcast<i32>(_e4091_) {
                                                    case 0: {
                                                        phi_9894_ = _e402_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_9894_ = _e402_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_9894_ = _e402_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_9894_ = _e402_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4112_ = phi_9894_;
                                                switch bitcast<i32>(_e4091_) {
                                                    case 0: {
                                                        phi_9905_ = _e409_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_9905_ = _e409_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_9905_ = _e409_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_9905_ = _e409_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4119_ = phi_9905_;
                                                switch bitcast<i32>(_e4091_) {
                                                    case 0: {
                                                        phi_9916_ = _e416_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_9916_ = _e416_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_9916_ = _e416_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_9916_ = _e416_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4126_ = phi_9916_;
                                                switch bitcast<i32>(_e4091_) {
                                                    case 0: {
                                                        phi_9927_ = _e423_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_9927_ = _e423_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_9927_ = _e423_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_9927_ = _e423_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4133_ = phi_9927_;
                                                let _e4134_ = bitcast<u32>(_e4105_);
                                                let _e4135_ = (_e4134_ & 2139095040u);
                                                if (_e4135_ != 2139095040u) {
                                                    if (_e4105_ <= 0f) {
                                                        phi_10111_ = 0f;
                                                    } else {
                                                        if (_e4105_ >= 0.999995f) {
                                                            phi_10110_ = 0.999995f;
                                                        } else {
                                                            if (_e4135_ == 2139095040u) {
                                                                phi_10104_ = true;
                                                            } else {
                                                                phi_10104_ = (_e4135_ == 0u);
                                                            }
                                                            let _e4144_ = phi_10104_;
                                                            phi_10110_ = bitcast<f32>(select(_e4134_, 0u, _e4144_));
                                                        }
                                                        let _e4148_ = phi_10110_;
                                                        phi_10111_ = _e4148_;
                                                    }
                                                    let _e4150_ = phi_10111_;
                                                    phi_10118_ = _e4150_;
                                                } else {
                                                    phi_10118_ = select(0f, 0.999995f, (_e4134_ == 2139095040u));
                                                }
                                                let _e4152_ = phi_10118_;
                                                let _e4153_ = bitcast<u32>(_e4112_);
                                                let _e4154_ = (_e4153_ & 2139095040u);
                                                if (_e4154_ != 2139095040u) {
                                                    if (_e4112_ <= 0f) {
                                                        phi_10150_ = 0f;
                                                    } else {
                                                        if (_e4112_ >= 1f) {
                                                            phi_10149_ = 1f;
                                                        } else {
                                                            if (_e4154_ == 2139095040u) {
                                                                phi_10143_ = true;
                                                            } else {
                                                                phi_10143_ = (_e4154_ == 0u);
                                                            }
                                                            let _e4163_ = phi_10143_;
                                                            phi_10149_ = bitcast<f32>(select(_e4153_, 0u, _e4163_));
                                                        }
                                                        let _e4167_ = phi_10149_;
                                                        phi_10150_ = _e4167_;
                                                    }
                                                    let _e4169_ = phi_10150_;
                                                    phi_10157_ = _e4169_;
                                                } else {
                                                    phi_10157_ = select(0f, 1f, (_e4153_ == 2139095040u));
                                                }
                                                let _e4171_ = phi_10157_;
                                                let _e4172_ = bitcast<u32>(_e4119_);
                                                let _e4173_ = (_e4172_ & 2139095040u);
                                                if (_e4173_ != 2139095040u) {
                                                    if (_e4119_ <= 0f) {
                                                        phi_10189_ = 0f;
                                                    } else {
                                                        if (_e4119_ >= 1f) {
                                                            phi_10188_ = 1f;
                                                        } else {
                                                            if (_e4173_ == 2139095040u) {
                                                                phi_10182_ = true;
                                                            } else {
                                                                phi_10182_ = (_e4173_ == 0u);
                                                            }
                                                            let _e4182_ = phi_10182_;
                                                            phi_10188_ = bitcast<f32>(select(_e4172_, 0u, _e4182_));
                                                        }
                                                        let _e4186_ = phi_10188_;
                                                        phi_10189_ = _e4186_;
                                                    }
                                                    let _e4188_ = phi_10189_;
                                                    phi_10196_ = _e4188_;
                                                } else {
                                                    phi_10196_ = select(0f, 1f, (_e4172_ == 2139095040u));
                                                }
                                                let _e4190_ = phi_10196_;
                                                let _e4191_ = bitcast<u32>(_e4126_);
                                                let _e4192_ = (_e4191_ & 2139095040u);
                                                if (_e4192_ != 2139095040u) {
                                                    if (_e4126_ <= 0f) {
                                                        phi_10228_ = 0f;
                                                    } else {
                                                        if (_e4126_ >= 64f) {
                                                            phi_10227_ = 64f;
                                                        } else {
                                                            if (_e4192_ == 2139095040u) {
                                                                phi_10221_ = true;
                                                            } else {
                                                                phi_10221_ = (_e4192_ == 0u);
                                                            }
                                                            let _e4201_ = phi_10221_;
                                                            phi_10227_ = bitcast<f32>(select(_e4191_, 0u, _e4201_));
                                                        }
                                                        let _e4205_ = phi_10227_;
                                                        phi_10228_ = _e4205_;
                                                    }
                                                    let _e4207_ = phi_10228_;
                                                    phi_10235_ = _e4207_;
                                                } else {
                                                    phi_10235_ = select(0f, 64f, (_e4191_ == 2139095040u));
                                                }
                                                let _e4209_ = phi_10235_;
                                                let _e4210_ = bitcast<u32>(_e4133_);
                                                let _e4211_ = (_e4210_ & 2139095040u);
                                                if (_e4211_ != 2139095040u) {
                                                    if (_e4133_ <= 0f) {
                                                        phi_10267_ = 0f;
                                                    } else {
                                                        if (_e4133_ >= 1f) {
                                                            phi_10266_ = 1f;
                                                        } else {
                                                            if (_e4211_ == 2139095040u) {
                                                                phi_10260_ = true;
                                                            } else {
                                                                phi_10260_ = (_e4211_ == 0u);
                                                            }
                                                            let _e4220_ = phi_10260_;
                                                            phi_10266_ = bitcast<f32>(select(_e4210_, 0u, _e4220_));
                                                        }
                                                        let _e4224_ = phi_10266_;
                                                        phi_10267_ = _e4224_;
                                                    }
                                                    let _e4226_ = phi_10267_;
                                                    phi_10274_ = _e4226_;
                                                } else {
                                                    phi_10274_ = select(0f, 1f, (_e4210_ == 2139095040u));
                                                }
                                                let _e4228_ = phi_10274_;
                                                let _e4229_ = (_e4098_ + _e4098_);
                                                switch bitcast<i32>(_e4091_) {
                                                    case 0: {
                                                        phi_10391_ = _e451_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_10391_ = _e451_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_10391_ = _e451_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_10391_ = _e451_.w;
                                                        break;
                                                    }
                                                }
                                                let _e4236_ = phi_10391_;
                                                if (_e4190_ == 0f) {
                                                    phi_10891_ = true;
                                                } else {
                                                    phi_10891_ = (_e4228_ >= 1f);
                                                }
                                                let _e4240_ = phi_10891_;
                                                if _e4240_ {
                                                    phi_34921_ = _e4069_;
                                                } else {
                                                    if _e2358_ {
                                                        let _e4246_ = ((((_e4086_.member_1_ * 4u) + select(0u, 2u, _e200_)) * 128u) + (_e197_ & 127u));
                                                        if (_e4246_ < 2048u) {
                                                        } else {
                                                            phi_34919_ = true;
                                                            break;
                                                        }
                                                        let _e4249_ = lane_buf[_e4246_];
                                                        phi_10918_ = _e4249_;
                                                    } else {
                                                        phi_10918_ = 0f;
                                                    }
                                                    let _e4251_ = phi_10918_;
                                                    if _e2358_ {
                                                        let _e4257_ = ((((_e4086_.member_1_ * 4u) + select(1u, 3u, _e200_)) * 128u) + (_e197_ & 127u));
                                                        if (_e4257_ < 2048u) {
                                                        } else {
                                                            phi_34919_ = true;
                                                            break;
                                                        }
                                                        let _e4260_ = lane_buf[_e4257_];
                                                        phi_10938_ = _e4260_;
                                                    } else {
                                                        phi_10938_ = 0f;
                                                    }
                                                    let _e4262_ = phi_10938_;
                                                    let _e4265_ = ((16u + select(0u, 4u, _e200_)) + _e4086_.member_1_);
                                                    if (_e4265_ < 256u) {
                                                    } else {
                                                        phi_34919_ = true;
                                                        break;
                                                    }
                                                    let _e4268_ = aux_scratch[_e4265_];
                                                    let _e4271_ = (select(512u, 640u, _e200_) + _e197_);
                                                    let _e4272_ = (_e4271_ < 1536u);
                                                    if _e4272_ {
                                                    } else {
                                                        phi_34919_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e4271_] = _e4268_;
                                                    workgroupBarrier();
                                                    phi_34450_ = _e4069_;
                                                    phi_10969_ = type_15_(0u, 6u);
                                                    phi_10972_ = _e4268_;
                                                    phi_10974_ = false;
                                                    loop {
                                                        let _e4275_ = phi_34450_;
                                                        let _e4277_ = phi_10969_;
                                                        let _e4279_ = phi_10972_;
                                                        let _e4281_ = phi_10974_;
                                                        local_29_ = _e4279_;
                                                        local_30_ = _e4279_;
                                                        local_31_ = _e4279_;
                                                        local_32_ = _e4279_;
                                                        if (_e4277_.member < _e4277_.member_1_) {
                                                            phi_10970_ = type_15_((_e4277_.member + 1u), _e4277_.member_1_);
                                                            phi_10997_ = type_15_(1u, _e4277_.member);
                                                        } else {
                                                            phi_10970_ = _e4277_;
                                                            phi_10997_ = type_15_(0u, u32());
                                                        }
                                                        let _e4294_ = phi_10970_;
                                                        let _e4296_ = phi_10997_;
                                                        let _e4299_ = (bitcast<i32>(_e4296_.member) != 0i);
                                                        if _e4299_ {
                                                            if _e4281_ {
                                                                phi_34738_ = _e4275_;
                                                                phi_13838_ = _e4279_;
                                                                phi_13839_ = _e4281_;
                                                            } else {
                                                                let _e4300_ = (_e197_ == 0u);
                                                                if _e4300_ {
                                                                    phi_11020_ = _e4268_;
                                                                } else {
                                                                    let _e4301_ = (_e4271_ - 1u);
                                                                    if (_e4301_ < 1536u) {
                                                                    } else {
                                                                        phi_34736_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4304_ = scan_scratch[_e4301_];
                                                                    phi_11020_ = _e4304_;
                                                                }
                                                                let _e4306_ = phi_11020_;
                                                                if _e2358_ {
                                                                    let _e4307_ = (_e4236_ * _e4251_);
                                                                    let _e4309_ = bitcast<u32>((_e4229_ * _e4262_));
                                                                    let _e4310_ = (_e4309_ & 2139095040u);
                                                                    if (_e4310_ == 2139095040u) {
                                                                        phi_11048_ = true;
                                                                    } else {
                                                                        phi_11048_ = (_e4310_ == 0u);
                                                                    }
                                                                    let _e4314_ = phi_11048_;
                                                                    let _e4319_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e4309_, 0u, _e4314_))) & 2147483647u));
                                                                    if (_e4319_ != _e4319_) {
                                                                        phi_24244_ = true;
                                                                    } else {
                                                                        phi_24244_ = (1000000000000000000f <= _e4319_);
                                                                    }
                                                                    let _e4323_ = phi_24244_;
                                                                    let _e4326_ = (_e4209_ <= 0f);
                                                                    let _e4327_ = select((_e4209_ * select(_e4319_, 1000000000000000000f, _e4323_)), 0f, _e4326_);
                                                                    let _e4328_ = (1f + _e4327_);
                                                                    let _e4331_ = bitcast<f32>((2129859011u - bitcast<u32>(_e4328_)));
                                                                    let _e4335_ = (_e4331_ + (_e4331_ * (1f - (_e4328_ * _e4331_))));
                                                                    let _e4343_ = (1f - (_e4171_ * select((_e4335_ + (_e4335_ * (1f - (_e4328_ * _e4335_)))), 1f, (_e4327_ <= 0f))));
                                                                    if (_e4343_ != _e4343_) {
                                                                        phi_24304_ = true;
                                                                    } else {
                                                                        phi_24304_ = (0f >= _e4343_);
                                                                    }
                                                                    let _e4347_ = phi_24304_;
                                                                    let _e4348_ = select(_e4343_, 0f, _e4347_);
                                                                    if (_e4348_ != _e4348_) {
                                                                        phi_24364_ = true;
                                                                    } else {
                                                                        phi_24364_ = (1f <= _e4348_);
                                                                    }
                                                                    let _e4352_ = phi_24364_;
                                                                    let _e4353_ = select(_e4348_, 1f, _e4352_);
                                                                    let _e4354_ = (_e4152_ * _e4306_);
                                                                    let _e4355_ = (1f - _e4228_);
                                                                    let _e4356_ = (_e4190_ * _e4355_);
                                                                    let _e4358_ = (_e4307_ - (_e4356_ * _e4354_));
                                                                    if (_e4358_ != _e4358_) {
                                                                        phi_24424_ = true;
                                                                    } else {
                                                                        phi_24424_ = (-1f >= _e4358_);
                                                                    }
                                                                    let _e4362_ = phi_24424_;
                                                                    let _e4363_ = select(_e4358_, -1f, _e4362_);
                                                                    if (_e4363_ != _e4363_) {
                                                                        phi_24484_ = true;
                                                                    } else {
                                                                        phi_24484_ = (1f <= _e4363_);
                                                                    }
                                                                    let _e4367_ = phi_24484_;
                                                                    let _e4368_ = select(_e4363_, 1f, _e4367_);
                                                                    let _e4377_ = select(0f, _e4358_, (bitcast<f32>((bitcast<u32>(_e4358_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                                    let _e4378_ = (_e4377_ * 499.99997f);
                                                                    if (_e4378_ != _e4378_) {
                                                                        phi_24544_ = true;
                                                                    } else {
                                                                        phi_24544_ = (0f >= _e4378_);
                                                                    }
                                                                    let _e4382_ = phi_24544_;
                                                                    let _e4383_ = select(_e4378_, 0f, _e4382_);
                                                                    if (_e4383_ != _e4383_) {
                                                                        phi_24604_ = true;
                                                                    } else {
                                                                        phi_24604_ = (1f <= _e4383_);
                                                                    }
                                                                    let _e4387_ = phi_24604_;
                                                                    let _e4388_ = select(_e4383_, 1f, _e4387_);
                                                                    let _e4394_ = (_e4377_ - 0.002f);
                                                                    if (_e4394_ != _e4394_) {
                                                                        phi_24664_ = true;
                                                                    } else {
                                                                        phi_24664_ = (0f >= _e4394_);
                                                                    }
                                                                    let _e4398_ = phi_24664_;
                                                                    let _e4400_ = ((0.001f * (((_e4388_ * _e4388_) * _e4388_) * (2f - _e4388_))) + select(_e4394_, 0f, _e4398_));
                                                                    let _e4404_ = (_e4228_ <= 0f);
                                                                    let _e4411_ = bitcast<u32>((((1f - (_e4228_ * _e4353_)) * _e4354_) + (_e4353_ * select(((_e4355_ * _e4400_) + (_e4228_ * (_e4368_ * (1f - (0.33333334f * (_e4368_ * _e4368_)))))), _e4400_, _e4404_))));
                                                                    let _e4412_ = (_e4411_ & 2139095040u);
                                                                    if (_e4412_ == 2139095040u) {
                                                                        phi_11497_ = true;
                                                                    } else {
                                                                        phi_11497_ = (_e4412_ == 0u);
                                                                    }
                                                                    let _e4416_ = phi_11497_;
                                                                    let _e4419_ = bitcast<u32>(_e4307_);
                                                                    let _e4420_ = (_e4419_ & 2139095040u);
                                                                    if (_e4420_ == 2139095040u) {
                                                                        phi_11545_ = true;
                                                                    } else {
                                                                        phi_11545_ = (_e4420_ == 0u);
                                                                    }
                                                                    let _e4424_ = phi_11545_;
                                                                    let _e4427_ = bitcast<u32>(_e4262_);
                                                                    let _e4428_ = (_e4427_ & 2139095040u);
                                                                    if (_e4428_ == 2139095040u) {
                                                                        phi_11561_ = true;
                                                                    } else {
                                                                        phi_11561_ = (_e4428_ == 0u);
                                                                    }
                                                                    let _e4432_ = phi_11561_;
                                                                    let _e4435_ = bitcast<u32>(_e4306_);
                                                                    let _e4436_ = (_e4435_ & 2139095040u);
                                                                    if (_e4436_ == 2139095040u) {
                                                                        phi_11577_ = true;
                                                                    } else {
                                                                        phi_11577_ = (_e4436_ == 0u);
                                                                    }
                                                                    let _e4440_ = phi_11577_;
                                                                    let _e4444_ = bitcast<u32>((_e4229_ * bitcast<f32>(select(_e4427_, 0u, _e4432_))));
                                                                    let _e4445_ = (_e4444_ & 2139095040u);
                                                                    if (_e4445_ == 2139095040u) {
                                                                        phi_11594_ = true;
                                                                    } else {
                                                                        phi_11594_ = (_e4445_ == 0u);
                                                                    }
                                                                    let _e4449_ = phi_11594_;
                                                                    let _e4452_ = abs(bitcast<f32>(select(_e4444_, 0u, _e4449_)));
                                                                    if (_e4452_ != _e4452_) {
                                                                        phi_24724_ = true;
                                                                    } else {
                                                                        phi_24724_ = (1000000000000000000f <= _e4452_);
                                                                    }
                                                                    let _e4456_ = phi_24724_;
                                                                    if _e4326_ {
                                                                        phi_11607_ = 0f;
                                                                    } else {
                                                                        phi_11607_ = (_e4209_ * select(_e4452_, 1000000000000000000f, _e4456_));
                                                                    }
                                                                    let _e4460_ = phi_11607_;
                                                                    if (_e4460_ <= 0f) {
                                                                        phi_11624_ = 1f;
                                                                    } else {
                                                                        let _e4462_ = (1f + _e4460_);
                                                                        let _e4465_ = bitcast<f32>((2129859011u - bitcast<u32>(_e4462_)));
                                                                        let _e4469_ = (_e4465_ + (_e4465_ * (1f - (_e4462_ * _e4465_))));
                                                                        phi_11624_ = (_e4469_ + (_e4469_ * (1f - (_e4462_ * _e4469_))));
                                                                    }
                                                                    let _e4475_ = phi_11624_;
                                                                    let _e4477_ = (1f - (_e4171_ * _e4475_));
                                                                    let _e4478_ = bitcast<u32>(_e4477_);
                                                                    let _e4479_ = (_e4478_ & 2139095040u);
                                                                    let _e4480_ = (_e4479_ == 2139095040u);
                                                                    if _e4480_ {
                                                                        if ((_e4478_ & 2147483647u) > 2139095040u) {
                                                                            phi_11671_ = f32();
                                                                            phi_11672_ = true;
                                                                        } else {
                                                                            let _e4495_ = ((_e4478_ & 2147483648u) == 0u);
                                                                            if _e4495_ {
                                                                                phi_11669_ = 1f;
                                                                            } else {
                                                                                phi_11669_ = f32();
                                                                            }
                                                                            let _e4497_ = phi_11669_;
                                                                            phi_11671_ = _e4497_;
                                                                            phi_11672_ = select(true, false, _e4495_);
                                                                        }
                                                                        let _e4500_ = phi_11671_;
                                                                        let _e4502_ = phi_11672_;
                                                                        phi_11751_ = select(_e4500_, 0f, _e4502_);
                                                                    } else {
                                                                        if (_e4477_ < 0f) {
                                                                            phi_11750_ = 0f;
                                                                        } else {
                                                                            if (_e4477_ > 1f) {
                                                                                phi_11749_ = 1f;
                                                                            } else {
                                                                                if _e4480_ {
                                                                                    phi_11743_ = true;
                                                                                } else {
                                                                                    phi_11743_ = (_e4479_ == 0u);
                                                                                }
                                                                                let _e4485_ = phi_11743_;
                                                                                phi_11749_ = bitcast<f32>(select(_e4478_, 0u, _e4485_));
                                                                            }
                                                                            let _e4489_ = phi_11749_;
                                                                            phi_11750_ = _e4489_;
                                                                        }
                                                                        let _e4491_ = phi_11750_;
                                                                        phi_11751_ = _e4491_;
                                                                    }
                                                                    let _e4505_ = phi_11751_;
                                                                    let _e4508_ = (bitcast<f32>(select(_e4419_, 0u, _e4424_)) - (_e4356_ * (_e4152_ * bitcast<f32>(select(_e4435_, 0u, _e4440_)))));
                                                                    let _e4514_ = (select(0f, _e4508_, (bitcast<f32>((bitcast<u32>(_e4508_) & 2147483647u)) <= 340282350000000000000000000000000000000f)) * 499.99997f);
                                                                    let _e4516_ = select(_e4514_, 0f, (_e4514_ < 0f));
                                                                    let _e4518_ = select(_e4516_, 1f, (_e4516_ > 1f));
                                                                    let _e4522_ = ((_e4518_ * _e4518_) * (3f - (2f * _e4518_)));
                                                                    if (abs(_e4508_) < 1f) {
                                                                        phi_11883_ = (1f - (_e4508_ * _e4508_));
                                                                    } else {
                                                                        phi_11883_ = 0f;
                                                                    }
                                                                    let _e4528_ = phi_11883_;
                                                                    if _e4404_ {
                                                                        phi_11891_ = _e4522_;
                                                                    } else {
                                                                        phi_11891_ = ((_e4355_ * _e4522_) + (_e4228_ * _e4528_));
                                                                    }
                                                                    let _e4533_ = phi_11891_;
                                                                    let _e4540_ = (_e4152_ * ((1f - (_e4228_ * _e4505_)) - (((_e4505_ * _e4190_) * _e4355_) * _e4533_)));
                                                                    let _e4541_ = bitcast<u32>(_e4540_);
                                                                    let _e4542_ = (_e4541_ & 2139095040u);
                                                                    let _e4543_ = (_e4542_ == 2139095040u);
                                                                    if _e4543_ {
                                                                        if ((_e4541_ & 2147483647u) > 2139095040u) {
                                                                            phi_11948_ = f32();
                                                                            phi_11949_ = true;
                                                                        } else {
                                                                            let _e4558_ = ((_e4541_ & 2147483648u) == 0u);
                                                                            if _e4558_ {
                                                                                phi_11946_ = 0.999995f;
                                                                            } else {
                                                                                phi_11946_ = f32();
                                                                            }
                                                                            let _e4560_ = phi_11946_;
                                                                            phi_11948_ = _e4560_;
                                                                            phi_11949_ = select(true, false, _e4558_);
                                                                        }
                                                                        let _e4563_ = phi_11948_;
                                                                        let _e4565_ = phi_11949_;
                                                                        if _e4565_ {
                                                                            phi_11969_ = -0.999995f;
                                                                        } else {
                                                                            phi_11969_ = _e4563_;
                                                                        }
                                                                        let _e4567_ = phi_11969_;
                                                                        phi_12028_ = _e4567_;
                                                                    } else {
                                                                        if (_e4540_ < -0.999995f) {
                                                                            phi_12027_ = -0.999995f;
                                                                        } else {
                                                                            if (_e4540_ > 0.999995f) {
                                                                                phi_12026_ = 0.999995f;
                                                                            } else {
                                                                                if _e4543_ {
                                                                                    phi_12020_ = true;
                                                                                } else {
                                                                                    phi_12020_ = (_e4542_ == 0u);
                                                                                }
                                                                                let _e4548_ = phi_12020_;
                                                                                phi_12026_ = bitcast<f32>(select(_e4541_, 0u, _e4548_));
                                                                            }
                                                                            let _e4552_ = phi_12026_;
                                                                            phi_12027_ = _e4552_;
                                                                        }
                                                                        let _e4554_ = phi_12027_;
                                                                        phi_12028_ = _e4554_;
                                                                    }
                                                                    let _e4569_ = phi_12028_;
                                                                    phi_12031_ = type_29_(bitcast<f32>(select(_e4411_, 0u, _e4416_)), _e4569_);
                                                                } else {
                                                                    phi_12031_ = type_29_(0f, 1f);
                                                                }
                                                                let _e4572_ = phi_12031_;
                                                                if _e2358_ {
                                                                    if ((bitcast<u32>(_e4572_.member) & 2139095040u) != 2139095040u) {
                                                                        let _e4580_ = ((bitcast<u32>(_e4279_) & 2139095040u) != 2139095040u);
                                                                        if _e4580_ {
                                                                            let _e4581_ = abs(_e4572_.member);
                                                                            let _e4582_ = abs(_e4279_);
                                                                            let _e4584_ = select(_e4582_, _e4581_, (_e4581_ > _e4582_));
                                                                            let _e4586_ = select(1f, _e4584_, (_e4584_ > 1f));
                                                                            if ((bitcast<u32>(_e4586_) & 2139095040u) != 2139095040u) {
                                                                                let _e4592_ = (_e4586_ <= 0f);
                                                                                if _e4592_ {
                                                                                    phi_12155_ = f32();
                                                                                } else {
                                                                                    if (_e4586_ < 0.00001f) {
                                                                                        let _e4624_ = (select(0.000000000000000000000001f, _e4586_, (_e4586_ > 0.000000000000000000000001f)) * 18446744000000000000f);
                                                                                        if (_e4624_ != _e4624_) {
                                                                                            phi_24814_ = true;
                                                                                        } else {
                                                                                            phi_24814_ = (0.000001f >= _e4624_);
                                                                                        }
                                                                                        let _e4628_ = phi_24814_;
                                                                                        let _e4629_ = select(_e4624_, 0.000001f, _e4628_);
                                                                                        let _e4632_ = bitcast<f32>((2129859011u - bitcast<u32>(_e4629_)));
                                                                                        let _e4636_ = (_e4632_ + (_e4632_ * (1f - (_e4629_ * _e4632_))));
                                                                                        let _e4640_ = (_e4636_ + (_e4636_ * (1f - (_e4629_ * _e4636_))));
                                                                                        let _e4646_ = bitcast<u32>(((_e4640_ + (_e4640_ * (1f - (_e4629_ * _e4640_)))) * 18446744000000000000f));
                                                                                        let _e4647_ = (_e4646_ & 2139095040u);
                                                                                        if (_e4647_ == 2139095040u) {
                                                                                            phi_12113_ = true;
                                                                                        } else {
                                                                                            phi_12113_ = (_e4647_ == 0u);
                                                                                        }
                                                                                        let _e4651_ = phi_12113_;
                                                                                        phi_12154_ = bitcast<f32>(select(_e4646_, 0u, _e4651_));
                                                                                    } else {
                                                                                        if (_e4586_ != _e4586_) {
                                                                                            phi_24754_ = true;
                                                                                        } else {
                                                                                            phi_24754_ = (0.000001f >= _e4586_);
                                                                                        }
                                                                                        let _e4597_ = phi_24754_;
                                                                                        let _e4598_ = select(_e4586_, 0.000001f, _e4597_);
                                                                                        let _e4601_ = bitcast<f32>((2129859011u - bitcast<u32>(_e4598_)));
                                                                                        let _e4605_ = (_e4601_ + (_e4601_ * (1f - (_e4598_ * _e4601_))));
                                                                                        let _e4609_ = (_e4605_ + (_e4605_ * (1f - (_e4598_ * _e4605_))));
                                                                                        let _e4614_ = bitcast<u32>((_e4609_ + (_e4609_ * (1f - (_e4598_ * _e4609_)))));
                                                                                        let _e4615_ = (_e4614_ & 2139095040u);
                                                                                        if (_e4615_ == 2139095040u) {
                                                                                            phi_12148_ = true;
                                                                                        } else {
                                                                                            phi_12148_ = (_e4615_ == 0u);
                                                                                        }
                                                                                        let _e4619_ = phi_12148_;
                                                                                        phi_12154_ = bitcast<f32>(select(_e4614_, 0u, _e4619_));
                                                                                    }
                                                                                    let _e4655_ = phi_12154_;
                                                                                    phi_12155_ = _e4655_;
                                                                                }
                                                                                let _e4657_ = phi_12155_;
                                                                                phi_12156_ = _e4657_;
                                                                                phi_12157_ = _e4592_;
                                                                            } else {
                                                                                phi_12156_ = f32();
                                                                                phi_12157_ = true;
                                                                            }
                                                                            let _e4659_ = phi_12156_;
                                                                            let _e4661_ = phi_12157_;
                                                                            phi_12163_ = (abs((_e4572_.member - _e4279_)) * select(_e4659_, 0f, _e4661_));
                                                                        } else {
                                                                            phi_12163_ = f32();
                                                                        }
                                                                        let _e4665_ = phi_12163_;
                                                                        phi_12165_ = _e4665_;
                                                                        phi_12166_ = select(true, false, _e4580_);
                                                                    } else {
                                                                        phi_12165_ = f32();
                                                                        phi_12166_ = true;
                                                                    }
                                                                    let _e4668_ = phi_12165_;
                                                                    let _e4670_ = phi_12166_;
                                                                    phi_12171_ = select(_e4668_, 1000000000f, _e4670_);
                                                                } else {
                                                                    phi_12171_ = 0f;
                                                                }
                                                                let _e4673_ = phi_12171_;
                                                                let _e4674_ = (_e196_ < 128u);
                                                                if _e4674_ {
                                                                    let _e4675_ = (48u + _e197_);
                                                                    if (_e4675_ < 256u) {
                                                                    } else {
                                                                        phi_34736_ = true;
                                                                        break;
                                                                    }
                                                                    aux_scratch[_e4675_] = _e4673_;
                                                                }
                                                                workgroupBarrier();
                                                                let _e4678_ = (_e196_ >= 128u);
                                                                if _e4678_ {
                                                                    let _e4679_ = (48u + _e197_);
                                                                    let _e4680_ = (_e4679_ < 256u);
                                                                    if _e4680_ {
                                                                    } else {
                                                                        phi_34736_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4682_ = aux_scratch[_e4679_];
                                                                    if _e4680_ {
                                                                    } else {
                                                                        phi_34736_ = true;
                                                                        break;
                                                                    }
                                                                    aux_scratch[_e4679_] = select(_e4682_, _e4673_, (_e4673_ > _e4682_));
                                                                }
                                                                workgroupBarrier();
                                                                phi_12209_ = 64u;
                                                                loop {
                                                                    let _e4686_ = phi_12209_;
                                                                    let _e4687_ = (_e4686_ > 0u);
                                                                    if _e4687_ {
                                                                        if (_e197_ < _e4686_) {
                                                                            if _e4674_ {
                                                                                let _e4689_ = (48u + _e197_);
                                                                                let _e4690_ = (_e4689_ < 256u);
                                                                                if _e4690_ {
                                                                                } else {
                                                                                    phi_34441_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e4692_ = aux_scratch[_e4689_];
                                                                                let _e4693_ = (_e4689_ + _e4686_);
                                                                                if (_e4693_ < 256u) {
                                                                                } else {
                                                                                    phi_34441_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e4696_ = aux_scratch[_e4693_];
                                                                                if _e4690_ {
                                                                                } else {
                                                                                    phi_34441_ = true;
                                                                                    break;
                                                                                }
                                                                                aux_scratch[_e4689_] = select(_e4692_, _e4696_, (_e4696_ > _e4692_));
                                                                            }
                                                                        }
                                                                        workgroupBarrier();
                                                                        phi_12210_ = (_e4686_ >> bitcast<u32>(1i));
                                                                    } else {
                                                                        phi_12210_ = u32();
                                                                    }
                                                                    let _e4702_ = phi_12210_;
                                                                    phi_12209_ = _e4702_;
                                                                    phi_34441_ = _e4275_;
                                                                    if !(_e4687_) {
                                                                        break;
                                                                    }
                                                                }
                                                                let _e4705_ = phi_34441_;
                                                                phi_34736_ = _e4705_;
                                                                if _e4705_ {
                                                                    break;
                                                                }
                                                                let _e4707_ = aux_scratch[48];
                                                                workgroupBarrier();
                                                                if (_e4707_ <= 0.0000005f) {
                                                                    phi_34739_ = _e4705_;
                                                                    phi_13836_ = _e4279_;
                                                                    phi_13837_ = true;
                                                                } else {
                                                                    if _e2358_ {
                                                                        phi_12269_ = type_29_(_e4572_.member_1_, (_e4572_.member - (_e4572_.member_1_ * _e4306_)));
                                                                    } else {
                                                                        phi_12269_ = type_29_(1f, 0f);
                                                                    }
                                                                    let _e4713_ = phi_12269_;
                                                                    let _e4716_ = select(0u, 256u, _e200_);
                                                                    let _e4717_ = (_e197_ & 127u);
                                                                    let _e4718_ = (_e4716_ + _e4717_);
                                                                    let _e4719_ = (_e4718_ < 1536u);
                                                                    if _e4719_ {
                                                                    } else {
                                                                        phi_34736_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e4718_] = _e4713_.member;
                                                                    let _e4721_ = (_e4716_ + 128u);
                                                                    let _e4722_ = (_e4721_ + _e4717_);
                                                                    let _e4723_ = (_e4722_ < 1536u);
                                                                    if _e4723_ {
                                                                    } else {
                                                                        phi_34736_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e4722_] = _e4713_.member_1_;
                                                                    workgroupBarrier();
                                                                    phi_12297_ = 1u;
                                                                    phi_12300_ = _e4713_;
                                                                    loop {
                                                                        let _e4726_ = phi_12297_;
                                                                        let _e4728_ = phi_12300_;
                                                                        local_27_ = _e4728_;
                                                                        local_28_ = _e4728_;
                                                                        let _e4729_ = (_e4726_ < 128u);
                                                                        if _e4729_ {
                                                                            if (_e197_ >= _e4726_) {
                                                                                let _e4732_ = ((_e197_ - _e4726_) & 127u);
                                                                                let _e4733_ = (_e4716_ + _e4732_);
                                                                                if (_e4733_ < 1536u) {
                                                                                } else {
                                                                                    phi_34625_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e4736_ = scan_scratch[_e4733_];
                                                                                let _e4737_ = (_e4721_ + _e4732_);
                                                                                if (_e4737_ < 1536u) {
                                                                                } else {
                                                                                    phi_34625_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e4740_ = scan_scratch[_e4737_];
                                                                                phi_12340_ = type_29_((_e4728_.member * _e4736_), ((_e4728_.member * _e4740_) + _e4728_.member_1_));
                                                                            } else {
                                                                                phi_12340_ = _e4728_;
                                                                            }
                                                                            let _e4748_ = phi_12340_;
                                                                            workgroupBarrier();
                                                                            if _e4719_ {
                                                                            } else {
                                                                                phi_34625_ = true;
                                                                                break;
                                                                            }
                                                                            scan_scratch[_e4718_] = _e4748_.member;
                                                                            if _e4723_ {
                                                                            } else {
                                                                                phi_34625_ = true;
                                                                                break;
                                                                            }
                                                                            scan_scratch[_e4722_] = _e4748_.member_1_;
                                                                            workgroupBarrier();
                                                                            phi_12298_ = (_e4726_ << bitcast<u32>(1i));
                                                                            phi_12301_ = _e4748_;
                                                                        } else {
                                                                            phi_12298_ = u32();
                                                                            phi_12301_ = type_29_();
                                                                        }
                                                                        let _e4754_ = phi_12298_;
                                                                        let _e4756_ = phi_12301_;
                                                                        phi_12297_ = _e4754_;
                                                                        phi_12300_ = _e4756_;
                                                                        phi_34625_ = _e4705_;
                                                                        if !(_e4729_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e4759_ = phi_34625_;
                                                                    phi_34736_ = _e4759_;
                                                                    if _e4759_ {
                                                                        break;
                                                                    }
                                                                    let _e4761_ = local_27_;
                                                                    let _e4764_ = local_28_;
                                                                    if _e2357_ {
                                                                        if (_e2356_ <= 128u) {
                                                                            phi_12376_ = (_e2356_ - 1u);
                                                                        } else {
                                                                            phi_12376_ = 127u;
                                                                        }
                                                                        let _e4771_ = phi_12376_;
                                                                        let _e4772_ = (_e4771_ & 127u);
                                                                        if ((_e4716_ + _e4772_) < 1536u) {
                                                                        } else {
                                                                            phi_34736_ = true;
                                                                            break;
                                                                        }
                                                                        if ((_e4721_ + _e4772_) < 1536u) {
                                                                        } else {
                                                                            phi_34736_ = true;
                                                                            break;
                                                                        }
                                                                    }
                                                                    workgroupBarrier();
                                                                    phi_34640_ = _e4759_;
                                                                    phi_12398_ = type_36_(0i, 3i);
                                                                    phi_12401_ = _e4279_;
                                                                    phi_12403_ = 1f;
                                                                    phi_12405_ = false;
                                                                    phi_12407_ = _e4281_;
                                                                    loop {
                                                                        let _e4779_ = phi_34640_;
                                                                        let _e4781_ = phi_12398_;
                                                                        let _e4783_ = phi_12401_;
                                                                        let _e4785_ = phi_12403_;
                                                                        let _e4787_ = phi_12405_;
                                                                        let _e4789_ = phi_12407_;
                                                                        local_36_ = _e4783_;
                                                                        local_37_ = _e4789_;
                                                                        if (_e4781_.member < _e4781_.member_1_) {
                                                                            let _e4796_ = (_e4781_.member + 1i);
                                                                            if select(false, true, ((false == (_e4796_ > _e4781_.member)) != false)) {
                                                                                phi_12434_ = type_37_(0u, i32());
                                                                            } else {
                                                                                phi_12434_ = type_37_(1u, _e4796_);
                                                                            }
                                                                            let _e4806_ = phi_12434_;
                                                                            if (bitcast<i32>(_e4806_.member) != 0i) {
                                                                            } else {
                                                                                phi_34730_ = true;
                                                                                break;
                                                                            }
                                                                            phi_12399_ = type_36_(_e4806_.member_1_, _e4781_.member_1_);
                                                                            phi_12448_ = type_37_(1u, _e4781_.member);
                                                                        } else {
                                                                            phi_12399_ = _e4781_;
                                                                            phi_12448_ = type_37_(0u, i32());
                                                                        }
                                                                        let _e4816_ = phi_12399_;
                                                                        let _e4818_ = phi_12448_;
                                                                        let _e4822_ = (bitcast<i32>(_e4818_.member) != 0i);
                                                                        if _e4822_ {
                                                                            if _e4787_ {
                                                                                phi_34732_ = _e4779_;
                                                                                phi_13832_ = _e4783_;
                                                                                phi_13833_ = _e4785_;
                                                                                phi_13834_ = _e4787_;
                                                                                phi_13835_ = _e4789_;
                                                                            } else {
                                                                                if _e2358_ {
                                                                                    let _e4824_ = (_e4783_ + (_e4785_ * (((_e4761_.member * _e4268_) + _e4764_.member_1_) - _e4279_)));
                                                                                    let _e4825_ = bitcast<u32>(_e4824_);
                                                                                    let _e4826_ = (_e4825_ & 2139095040u);
                                                                                    let _e4827_ = (_e4826_ == 2139095040u);
                                                                                    if _e4827_ {
                                                                                        if ((_e4825_ & 2147483647u) > 2139095040u) {
                                                                                            phi_12508_ = f32();
                                                                                            phi_12509_ = true;
                                                                                        } else {
                                                                                            let _e4842_ = ((_e4825_ & 2147483648u) == 0u);
                                                                                            if _e4842_ {
                                                                                                phi_12506_ = 1000000f;
                                                                                            } else {
                                                                                                phi_12506_ = f32();
                                                                                            }
                                                                                            let _e4844_ = phi_12506_;
                                                                                            phi_12508_ = _e4844_;
                                                                                            phi_12509_ = select(true, false, _e4842_);
                                                                                        }
                                                                                        let _e4847_ = phi_12508_;
                                                                                        let _e4849_ = phi_12509_;
                                                                                        if _e4849_ {
                                                                                            phi_12529_ = -1000000f;
                                                                                        } else {
                                                                                            phi_12529_ = _e4847_;
                                                                                        }
                                                                                        let _e4851_ = phi_12529_;
                                                                                        phi_12588_ = _e4851_;
                                                                                    } else {
                                                                                        if (_e4824_ < -1000000f) {
                                                                                            phi_12587_ = -1000000f;
                                                                                        } else {
                                                                                            if (_e4824_ > 1000000f) {
                                                                                                phi_12586_ = 1000000f;
                                                                                            } else {
                                                                                                if _e4827_ {
                                                                                                    phi_12580_ = true;
                                                                                                } else {
                                                                                                    phi_12580_ = (_e4826_ == 0u);
                                                                                                }
                                                                                                let _e4832_ = phi_12580_;
                                                                                                phi_12586_ = bitcast<f32>(select(_e4825_, 0u, _e4832_));
                                                                                            }
                                                                                            let _e4836_ = phi_12586_;
                                                                                            phi_12587_ = _e4836_;
                                                                                        }
                                                                                        let _e4838_ = phi_12587_;
                                                                                        phi_12588_ = _e4838_;
                                                                                    }
                                                                                    let _e4853_ = phi_12588_;
                                                                                    phi_12589_ = _e4853_;
                                                                                } else {
                                                                                    phi_12589_ = _e4268_;
                                                                                }
                                                                                let _e4855_ = phi_12589_;
                                                                                let _e4856_ = (select(768u, 896u, _e200_) + _e197_);
                                                                                if (_e4856_ < 1536u) {
                                                                                } else {
                                                                                    phi_34730_ = true;
                                                                                    break;
                                                                                }
                                                                                scan_scratch[_e4856_] = _e4855_;
                                                                                workgroupBarrier();
                                                                                if _e4300_ {
                                                                                    phi_12610_ = _e4268_;
                                                                                } else {
                                                                                    let _e4859_ = (_e4856_ - 1u);
                                                                                    if (_e4859_ < 1536u) {
                                                                                    } else {
                                                                                        phi_34730_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e4862_ = scan_scratch[_e4859_];
                                                                                    phi_12610_ = _e4862_;
                                                                                }
                                                                                let _e4864_ = phi_12610_;
                                                                                if _e2358_ {
                                                                                    let _e4867_ = bitcast<u32>((_e4229_ * _e4262_));
                                                                                    let _e4868_ = (_e4867_ & 2139095040u);
                                                                                    if (_e4868_ == 2139095040u) {
                                                                                        phi_12638_ = true;
                                                                                    } else {
                                                                                        phi_12638_ = (_e4868_ == 0u);
                                                                                    }
                                                                                    let _e4872_ = phi_12638_;
                                                                                    let _e4877_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e4867_, 0u, _e4872_))) & 2147483647u));
                                                                                    if (_e4877_ != _e4877_) {
                                                                                        phi_24874_ = true;
                                                                                    } else {
                                                                                        phi_24874_ = (1000000000000000000f <= _e4877_);
                                                                                    }
                                                                                    let _e4881_ = phi_24874_;
                                                                                    let _e4885_ = select((_e4209_ * select(_e4877_, 1000000000000000000f, _e4881_)), 0f, (_e4209_ <= 0f));
                                                                                    let _e4886_ = (1f + _e4885_);
                                                                                    let _e4889_ = bitcast<f32>((2129859011u - bitcast<u32>(_e4886_)));
                                                                                    let _e4893_ = (_e4889_ + (_e4889_ * (1f - (_e4886_ * _e4889_))));
                                                                                    let _e4901_ = (1f - (_e4171_ * select((_e4893_ + (_e4893_ * (1f - (_e4886_ * _e4893_)))), 1f, (_e4885_ <= 0f))));
                                                                                    if (_e4901_ != _e4901_) {
                                                                                        phi_24934_ = true;
                                                                                    } else {
                                                                                        phi_24934_ = (0f >= _e4901_);
                                                                                    }
                                                                                    let _e4905_ = phi_24934_;
                                                                                    let _e4906_ = select(_e4901_, 0f, _e4905_);
                                                                                    if (_e4906_ != _e4906_) {
                                                                                        phi_24994_ = true;
                                                                                    } else {
                                                                                        phi_24994_ = (1f <= _e4906_);
                                                                                    }
                                                                                    let _e4910_ = phi_24994_;
                                                                                    let _e4911_ = select(_e4906_, 1f, _e4910_);
                                                                                    let _e4912_ = (_e4152_ * _e4864_);
                                                                                    let _e4913_ = (1f - _e4228_);
                                                                                    let _e4916_ = ((_e4236_ * _e4251_) - ((_e4190_ * _e4913_) * _e4912_));
                                                                                    if (_e4916_ != _e4916_) {
                                                                                        phi_25054_ = true;
                                                                                    } else {
                                                                                        phi_25054_ = (-1f >= _e4916_);
                                                                                    }
                                                                                    let _e4920_ = phi_25054_;
                                                                                    let _e4921_ = select(_e4916_, -1f, _e4920_);
                                                                                    if (_e4921_ != _e4921_) {
                                                                                        phi_25114_ = true;
                                                                                    } else {
                                                                                        phi_25114_ = (1f <= _e4921_);
                                                                                    }
                                                                                    let _e4925_ = phi_25114_;
                                                                                    let _e4926_ = select(_e4921_, 1f, _e4925_);
                                                                                    let _e4935_ = select(0f, _e4916_, (bitcast<f32>((bitcast<u32>(_e4916_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                                                    let _e4936_ = (_e4935_ * 499.99997f);
                                                                                    if (_e4936_ != _e4936_) {
                                                                                        phi_25174_ = true;
                                                                                    } else {
                                                                                        phi_25174_ = (0f >= _e4936_);
                                                                                    }
                                                                                    let _e4940_ = phi_25174_;
                                                                                    let _e4941_ = select(_e4936_, 0f, _e4940_);
                                                                                    if (_e4941_ != _e4941_) {
                                                                                        phi_25234_ = true;
                                                                                    } else {
                                                                                        phi_25234_ = (1f <= _e4941_);
                                                                                    }
                                                                                    let _e4945_ = phi_25234_;
                                                                                    let _e4946_ = select(_e4941_, 1f, _e4945_);
                                                                                    let _e4952_ = (_e4935_ - 0.002f);
                                                                                    if (_e4952_ != _e4952_) {
                                                                                        phi_25294_ = true;
                                                                                    } else {
                                                                                        phi_25294_ = (0f >= _e4952_);
                                                                                    }
                                                                                    let _e4956_ = phi_25294_;
                                                                                    let _e4958_ = ((0.001f * (((_e4946_ * _e4946_) * _e4946_) * (2f - _e4946_))) + select(_e4952_, 0f, _e4956_));
                                                                                    let _e4969_ = bitcast<u32>((((1f - (_e4228_ * _e4911_)) * _e4912_) + (_e4911_ * select(((_e4913_ * _e4958_) + (_e4228_ * (_e4926_ * (1f - (0.33333334f * (_e4926_ * _e4926_)))))), _e4958_, (_e4228_ <= 0f)))));
                                                                                    let _e4970_ = (_e4969_ & 2139095040u);
                                                                                    if (_e4970_ == 2139095040u) {
                                                                                        phi_13087_ = true;
                                                                                    } else {
                                                                                        phi_13087_ = (_e4970_ == 0u);
                                                                                    }
                                                                                    let _e4974_ = phi_13087_;
                                                                                    let _e4976_ = bitcast<f32>(select(_e4969_, 0u, _e4974_));
                                                                                    if ((bitcast<u32>(_e4976_) & 2139095040u) != 2139095040u) {
                                                                                        let _e4982_ = ((bitcast<u32>(_e4855_) & 2139095040u) != 2139095040u);
                                                                                        if _e4982_ {
                                                                                            let _e4983_ = abs(_e4976_);
                                                                                            let _e4984_ = abs(_e4855_);
                                                                                            let _e4986_ = select(_e4984_, _e4983_, (_e4983_ > _e4984_));
                                                                                            let _e4988_ = select(1f, _e4986_, (_e4986_ > 1f));
                                                                                            if ((bitcast<u32>(_e4988_) & 2139095040u) != 2139095040u) {
                                                                                                let _e4994_ = (_e4988_ <= 0f);
                                                                                                if _e4994_ {
                                                                                                    phi_13701_ = f32();
                                                                                                } else {
                                                                                                    if (_e4988_ < 0.00001f) {
                                                                                                        let _e5026_ = (select(0.000000000000000000000001f, _e4988_, (_e4988_ > 0.000000000000000000000001f)) * 18446744000000000000f);
                                                                                                        if (_e5026_ != _e5026_) {
                                                                                                            phi_25444_ = true;
                                                                                                        } else {
                                                                                                            phi_25444_ = (0.000001f >= _e5026_);
                                                                                                        }
                                                                                                        let _e5030_ = phi_25444_;
                                                                                                        let _e5031_ = select(_e5026_, 0.000001f, _e5030_);
                                                                                                        let _e5034_ = bitcast<f32>((2129859011u - bitcast<u32>(_e5031_)));
                                                                                                        let _e5038_ = (_e5034_ + (_e5034_ * (1f - (_e5031_ * _e5034_))));
                                                                                                        let _e5042_ = (_e5038_ + (_e5038_ * (1f - (_e5031_ * _e5038_))));
                                                                                                        let _e5048_ = bitcast<u32>(((_e5042_ + (_e5042_ * (1f - (_e5031_ * _e5042_)))) * 18446744000000000000f));
                                                                                                        let _e5049_ = (_e5048_ & 2139095040u);
                                                                                                        if (_e5049_ == 2139095040u) {
                                                                                                            phi_13659_ = true;
                                                                                                        } else {
                                                                                                            phi_13659_ = (_e5049_ == 0u);
                                                                                                        }
                                                                                                        let _e5053_ = phi_13659_;
                                                                                                        phi_13700_ = bitcast<f32>(select(_e5048_, 0u, _e5053_));
                                                                                                    } else {
                                                                                                        if (_e4988_ != _e4988_) {
                                                                                                            phi_25384_ = true;
                                                                                                        } else {
                                                                                                            phi_25384_ = (0.000001f >= _e4988_);
                                                                                                        }
                                                                                                        let _e4999_ = phi_25384_;
                                                                                                        let _e5000_ = select(_e4988_, 0.000001f, _e4999_);
                                                                                                        let _e5003_ = bitcast<f32>((2129859011u - bitcast<u32>(_e5000_)));
                                                                                                        let _e5007_ = (_e5003_ + (_e5003_ * (1f - (_e5000_ * _e5003_))));
                                                                                                        let _e5011_ = (_e5007_ + (_e5007_ * (1f - (_e5000_ * _e5007_))));
                                                                                                        let _e5016_ = bitcast<u32>((_e5011_ + (_e5011_ * (1f - (_e5000_ * _e5011_)))));
                                                                                                        let _e5017_ = (_e5016_ & 2139095040u);
                                                                                                        if (_e5017_ == 2139095040u) {
                                                                                                            phi_13694_ = true;
                                                                                                        } else {
                                                                                                            phi_13694_ = (_e5017_ == 0u);
                                                                                                        }
                                                                                                        let _e5021_ = phi_13694_;
                                                                                                        phi_13700_ = bitcast<f32>(select(_e5016_, 0u, _e5021_));
                                                                                                    }
                                                                                                    let _e5057_ = phi_13700_;
                                                                                                    phi_13701_ = _e5057_;
                                                                                                }
                                                                                                let _e5059_ = phi_13701_;
                                                                                                phi_13702_ = _e5059_;
                                                                                                phi_13703_ = _e4994_;
                                                                                            } else {
                                                                                                phi_13702_ = f32();
                                                                                                phi_13703_ = true;
                                                                                            }
                                                                                            let _e5061_ = phi_13702_;
                                                                                            let _e5063_ = phi_13703_;
                                                                                            phi_13709_ = (abs((_e4976_ - _e4855_)) * select(_e5061_, 0f, _e5063_));
                                                                                        } else {
                                                                                            phi_13709_ = f32();
                                                                                        }
                                                                                        let _e5067_ = phi_13709_;
                                                                                        phi_13711_ = _e5067_;
                                                                                        phi_13712_ = select(true, false, _e4982_);
                                                                                    } else {
                                                                                        phi_13711_ = f32();
                                                                                        phi_13712_ = true;
                                                                                    }
                                                                                    let _e5070_ = phi_13711_;
                                                                                    let _e5072_ = phi_13712_;
                                                                                    phi_13717_ = select(_e5070_, 1000000000f, _e5072_);
                                                                                } else {
                                                                                    phi_13717_ = 0f;
                                                                                }
                                                                                let _e5075_ = phi_13717_;
                                                                                if _e4674_ {
                                                                                    let _e5076_ = (48u + _e197_);
                                                                                    if (_e5076_ < 256u) {
                                                                                    } else {
                                                                                        phi_34730_ = true;
                                                                                        break;
                                                                                    }
                                                                                    aux_scratch[_e5076_] = _e5075_;
                                                                                }
                                                                                workgroupBarrier();
                                                                                if _e4678_ {
                                                                                    let _e5079_ = (48u + _e197_);
                                                                                    let _e5080_ = (_e5079_ < 256u);
                                                                                    if _e5080_ {
                                                                                    } else {
                                                                                        phi_34730_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5082_ = aux_scratch[_e5079_];
                                                                                    if _e5080_ {
                                                                                    } else {
                                                                                        phi_34730_ = true;
                                                                                        break;
                                                                                    }
                                                                                    aux_scratch[_e5079_] = select(_e5082_, _e5075_, (_e5075_ > _e5082_));
                                                                                }
                                                                                workgroupBarrier();
                                                                                phi_13755_ = 64u;
                                                                                loop {
                                                                                    let _e5086_ = phi_13755_;
                                                                                    let _e5087_ = (_e5086_ > 0u);
                                                                                    if _e5087_ {
                                                                                        if (_e197_ < _e5086_) {
                                                                                            if _e4674_ {
                                                                                                let _e5089_ = (48u + _e197_);
                                                                                                let _e5090_ = (_e5089_ < 256u);
                                                                                                if _e5090_ {
                                                                                                } else {
                                                                                                    phi_34631_ = true;
                                                                                                    break;
                                                                                                }
                                                                                                let _e5092_ = aux_scratch[_e5089_];
                                                                                                let _e5093_ = (_e5089_ + _e5086_);
                                                                                                if (_e5093_ < 256u) {
                                                                                                } else {
                                                                                                    phi_34631_ = true;
                                                                                                    break;
                                                                                                }
                                                                                                let _e5096_ = aux_scratch[_e5093_];
                                                                                                if _e5090_ {
                                                                                                } else {
                                                                                                    phi_34631_ = true;
                                                                                                    break;
                                                                                                }
                                                                                                aux_scratch[_e5089_] = select(_e5092_, _e5096_, (_e5096_ > _e5092_));
                                                                                            }
                                                                                        }
                                                                                        workgroupBarrier();
                                                                                        phi_13756_ = (_e5086_ >> bitcast<u32>(1i));
                                                                                    } else {
                                                                                        phi_13756_ = u32();
                                                                                    }
                                                                                    let _e5102_ = phi_13756_;
                                                                                    phi_13755_ = _e5102_;
                                                                                    phi_34631_ = _e4779_;
                                                                                    if !(_e5087_) {
                                                                                        break;
                                                                                    }
                                                                                }
                                                                                let _e5105_ = phi_34631_;
                                                                                phi_34730_ = _e5105_;
                                                                                if _e5105_ {
                                                                                    break;
                                                                                }
                                                                                let _e5106_ = aux_scratch[48];
                                                                                workgroupBarrier();
                                                                                if (_e5106_ <= _e4707_) {
                                                                                    phi_13812_ = true;
                                                                                } else {
                                                                                    phi_13812_ = (_e4818_.member_1_ == 2i);
                                                                                }
                                                                                let _e5110_ = phi_13812_;
                                                                                if _e5110_ {
                                                                                    if _e4272_ {
                                                                                    } else {
                                                                                        phi_34730_ = true;
                                                                                        break;
                                                                                    }
                                                                                    scan_scratch[_e4271_] = _e4855_;
                                                                                    workgroupBarrier();
                                                                                    phi_13830_ = select(_e4789_, true, (_e5106_ <= 0.0000005f));
                                                                                } else {
                                                                                    phi_13830_ = _e4789_;
                                                                                }
                                                                                let _e5114_ = phi_13830_;
                                                                                phi_34732_ = _e5105_;
                                                                                phi_13832_ = select(_e4783_, _e4855_, _e5110_);
                                                                                phi_13833_ = (_e4785_ * 0.5f);
                                                                                phi_13834_ = select(_e4787_, true, _e5110_);
                                                                                phi_13835_ = _e5114_;
                                                                            }
                                                                            let _e5119_ = phi_34732_;
                                                                            let _e5121_ = phi_13832_;
                                                                            let _e5123_ = phi_13833_;
                                                                            let _e5125_ = phi_13834_;
                                                                            let _e5127_ = phi_13835_;
                                                                            phi_34731_ = _e5119_;
                                                                            phi_12402_ = _e5121_;
                                                                            phi_12404_ = _e5123_;
                                                                            phi_12406_ = _e5125_;
                                                                            phi_12408_ = _e5127_;
                                                                        } else {
                                                                            phi_34731_ = _e4779_;
                                                                            phi_12402_ = f32();
                                                                            phi_12404_ = f32();
                                                                            phi_12406_ = bool();
                                                                            phi_12408_ = bool();
                                                                        }
                                                                        let _e5129_ = phi_34731_;
                                                                        let _e5131_ = phi_12402_;
                                                                        let _e5133_ = phi_12404_;
                                                                        let _e5135_ = phi_12406_;
                                                                        let _e5137_ = phi_12408_;
                                                                        phi_34640_ = _e5129_;
                                                                        phi_12398_ = _e4816_;
                                                                        phi_12401_ = _e5131_;
                                                                        phi_12403_ = _e5133_;
                                                                        phi_12405_ = _e5135_;
                                                                        phi_12407_ = _e5137_;
                                                                        phi_34730_ = _e5129_;
                                                                        if !(_e4822_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e5140_ = phi_34730_;
                                                                    phi_34736_ = _e5140_;
                                                                    if _e5140_ {
                                                                        break;
                                                                    }
                                                                    phi_34739_ = _e5140_;
                                                                    let _e11890_ = local_36_;
                                                                    phi_13836_ = _e11890_;
                                                                    let _e11893_ = local_37_;
                                                                    phi_13837_ = _e11893_;
                                                                }
                                                                let _e5142_ = phi_34739_;
                                                                let _e5144_ = phi_13836_;
                                                                let _e5146_ = phi_13837_;
                                                                phi_34738_ = _e5142_;
                                                                phi_13838_ = _e5144_;
                                                                phi_13839_ = _e5146_;
                                                            }
                                                            let _e5148_ = phi_34738_;
                                                            let _e5150_ = phi_13838_;
                                                            let _e5152_ = phi_13839_;
                                                            phi_34737_ = _e5148_;
                                                            phi_10973_ = _e5150_;
                                                            phi_10975_ = _e5152_;
                                                        } else {
                                                            phi_34737_ = _e4275_;
                                                            phi_10973_ = f32();
                                                            phi_10975_ = bool();
                                                        }
                                                        let _e5154_ = phi_34737_;
                                                        let _e5156_ = phi_10973_;
                                                        let _e5158_ = phi_10975_;
                                                        phi_34450_ = _e5154_;
                                                        phi_10969_ = _e4294_;
                                                        phi_10972_ = _e5156_;
                                                        phi_10974_ = _e5158_;
                                                        phi_34736_ = _e5154_;
                                                        if !(_e4299_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e5161_ = phi_34736_;
                                                    phi_34919_ = _e5161_;
                                                    if _e5161_ {
                                                        break;
                                                    }
                                                    if (_e197_ == 0u) {
                                                        phi_13853_ = _e4268_;
                                                    } else {
                                                        let _e5163_ = (_e4271_ - 1u);
                                                        if (_e5163_ < 1536u) {
                                                        } else {
                                                            phi_34919_ = true;
                                                            break;
                                                        }
                                                        let _e5166_ = scan_scratch[_e5163_];
                                                        phi_13853_ = _e5166_;
                                                    }
                                                    let _e5168_ = phi_13853_;
                                                    if _e2358_ {
                                                        let _e5172_ = (_e4236_ * _e4251_);
                                                        let _e5174_ = bitcast<u32>((_e4229_ * _e4262_));
                                                        let _e5175_ = (_e5174_ & 2139095040u);
                                                        if (_e5175_ == 2139095040u) {
                                                            phi_13881_ = true;
                                                        } else {
                                                            phi_13881_ = (_e5175_ == 0u);
                                                        }
                                                        let _e5179_ = phi_13881_;
                                                        let _e5184_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e5174_, 0u, _e5179_))) & 2147483647u));
                                                        if (_e5184_ != _e5184_) {
                                                            phi_25504_ = true;
                                                        } else {
                                                            phi_25504_ = (1000000000000000000f <= _e5184_);
                                                        }
                                                        let _e5188_ = phi_25504_;
                                                        let _e5191_ = (_e4209_ <= 0f);
                                                        let _e5192_ = select((_e4209_ * select(_e5184_, 1000000000000000000f, _e5188_)), 0f, _e5191_);
                                                        let _e5193_ = (1f + _e5192_);
                                                        let _e5196_ = bitcast<f32>((2129859011u - bitcast<u32>(_e5193_)));
                                                        let _e5200_ = (_e5196_ + (_e5196_ * (1f - (_e5193_ * _e5196_))));
                                                        let _e5208_ = (1f - (_e4171_ * select((_e5200_ + (_e5200_ * (1f - (_e5193_ * _e5200_)))), 1f, (_e5192_ <= 0f))));
                                                        if (_e5208_ != _e5208_) {
                                                            phi_25564_ = true;
                                                        } else {
                                                            phi_25564_ = (0f >= _e5208_);
                                                        }
                                                        let _e5212_ = phi_25564_;
                                                        let _e5213_ = select(_e5208_, 0f, _e5212_);
                                                        if (_e5213_ != _e5213_) {
                                                            phi_25624_ = true;
                                                        } else {
                                                            phi_25624_ = (1f <= _e5213_);
                                                        }
                                                        let _e5217_ = phi_25624_;
                                                        let _e5218_ = select(_e5213_, 1f, _e5217_);
                                                        let _e5219_ = (_e4152_ * _e5168_);
                                                        let _e5220_ = (1f - _e4228_);
                                                        let _e5221_ = (_e4190_ * _e5220_);
                                                        let _e5223_ = (_e5172_ - (_e5221_ * _e5219_));
                                                        if (_e5223_ != _e5223_) {
                                                            phi_25684_ = true;
                                                        } else {
                                                            phi_25684_ = (-1f >= _e5223_);
                                                        }
                                                        let _e5227_ = phi_25684_;
                                                        let _e5228_ = select(_e5223_, -1f, _e5227_);
                                                        if (_e5228_ != _e5228_) {
                                                            phi_25744_ = true;
                                                        } else {
                                                            phi_25744_ = (1f <= _e5228_);
                                                        }
                                                        let _e5232_ = phi_25744_;
                                                        let _e5233_ = select(_e5228_, 1f, _e5232_);
                                                        let _e5242_ = select(0f, _e5223_, (bitcast<f32>((bitcast<u32>(_e5223_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                        let _e5243_ = (_e5242_ * 499.99997f);
                                                        if (_e5243_ != _e5243_) {
                                                            phi_25804_ = true;
                                                        } else {
                                                            phi_25804_ = (0f >= _e5243_);
                                                        }
                                                        let _e5247_ = phi_25804_;
                                                        let _e5248_ = select(_e5243_, 0f, _e5247_);
                                                        if (_e5248_ != _e5248_) {
                                                            phi_25864_ = true;
                                                        } else {
                                                            phi_25864_ = (1f <= _e5248_);
                                                        }
                                                        let _e5252_ = phi_25864_;
                                                        let _e5253_ = select(_e5248_, 1f, _e5252_);
                                                        let _e5259_ = (_e5242_ - 0.002f);
                                                        if (_e5259_ != _e5259_) {
                                                            phi_25924_ = true;
                                                        } else {
                                                            phi_25924_ = (0f >= _e5259_);
                                                        }
                                                        let _e5263_ = phi_25924_;
                                                        let _e5265_ = ((0.001f * (((_e5253_ * _e5253_) * _e5253_) * (2f - _e5253_))) + select(_e5259_, 0f, _e5263_));
                                                        let _e5269_ = (_e4228_ <= 0f);
                                                        let _e5276_ = bitcast<u32>((((1f - (_e4228_ * _e5218_)) * _e5219_) + (_e5218_ * select(((_e5220_ * _e5265_) + (_e4228_ * (_e5233_ * (1f - (0.33333334f * (_e5233_ * _e5233_)))))), _e5265_, _e5269_))));
                                                        let _e5277_ = (_e5276_ & 2139095040u);
                                                        if (_e5277_ == 2139095040u) {
                                                            phi_14330_ = true;
                                                        } else {
                                                            phi_14330_ = (_e5277_ == 0u);
                                                        }
                                                        let _e5281_ = phi_14330_;
                                                        let _e5284_ = bitcast<u32>(_e5172_);
                                                        let _e5285_ = (_e5284_ & 2139095040u);
                                                        if (_e5285_ == 2139095040u) {
                                                            phi_14378_ = true;
                                                        } else {
                                                            phi_14378_ = (_e5285_ == 0u);
                                                        }
                                                        let _e5289_ = phi_14378_;
                                                        let _e5292_ = bitcast<u32>(_e4262_);
                                                        let _e5293_ = (_e5292_ & 2139095040u);
                                                        if (_e5293_ == 2139095040u) {
                                                            phi_14394_ = true;
                                                        } else {
                                                            phi_14394_ = (_e5293_ == 0u);
                                                        }
                                                        let _e5297_ = phi_14394_;
                                                        let _e5300_ = bitcast<u32>(_e5168_);
                                                        let _e5301_ = (_e5300_ & 2139095040u);
                                                        if (_e5301_ == 2139095040u) {
                                                            phi_14410_ = true;
                                                        } else {
                                                            phi_14410_ = (_e5301_ == 0u);
                                                        }
                                                        let _e5305_ = phi_14410_;
                                                        let _e5309_ = bitcast<u32>((_e4229_ * bitcast<f32>(select(_e5292_, 0u, _e5297_))));
                                                        let _e5310_ = (_e5309_ & 2139095040u);
                                                        if (_e5310_ == 2139095040u) {
                                                            phi_14427_ = true;
                                                        } else {
                                                            phi_14427_ = (_e5310_ == 0u);
                                                        }
                                                        let _e5314_ = phi_14427_;
                                                        let _e5317_ = abs(bitcast<f32>(select(_e5309_, 0u, _e5314_)));
                                                        if (_e5317_ != _e5317_) {
                                                            phi_25984_ = true;
                                                        } else {
                                                            phi_25984_ = (1000000000000000000f <= _e5317_);
                                                        }
                                                        let _e5321_ = phi_25984_;
                                                        if _e5191_ {
                                                            phi_14440_ = 0f;
                                                        } else {
                                                            phi_14440_ = (_e4209_ * select(_e5317_, 1000000000000000000f, _e5321_));
                                                        }
                                                        let _e5325_ = phi_14440_;
                                                        if (_e5325_ <= 0f) {
                                                            phi_14457_ = 1f;
                                                        } else {
                                                            let _e5327_ = (1f + _e5325_);
                                                            let _e5330_ = bitcast<f32>((2129859011u - bitcast<u32>(_e5327_)));
                                                            let _e5334_ = (_e5330_ + (_e5330_ * (1f - (_e5327_ * _e5330_))));
                                                            phi_14457_ = (_e5334_ + (_e5334_ * (1f - (_e5327_ * _e5334_))));
                                                        }
                                                        let _e5340_ = phi_14457_;
                                                        let _e5342_ = (1f - (_e4171_ * _e5340_));
                                                        let _e5343_ = bitcast<u32>(_e5342_);
                                                        let _e5344_ = (_e5343_ & 2139095040u);
                                                        let _e5345_ = (_e5344_ == 2139095040u);
                                                        if _e5345_ {
                                                            if ((_e5343_ & 2147483647u) > 2139095040u) {
                                                                phi_14504_ = f32();
                                                                phi_14505_ = true;
                                                            } else {
                                                                let _e5360_ = ((_e5343_ & 2147483648u) == 0u);
                                                                if _e5360_ {
                                                                    phi_14502_ = 1f;
                                                                } else {
                                                                    phi_14502_ = f32();
                                                                }
                                                                let _e5362_ = phi_14502_;
                                                                phi_14504_ = _e5362_;
                                                                phi_14505_ = select(true, false, _e5360_);
                                                            }
                                                            let _e5365_ = phi_14504_;
                                                            let _e5367_ = phi_14505_;
                                                            phi_14584_ = select(_e5365_, 0f, _e5367_);
                                                        } else {
                                                            if (_e5342_ < 0f) {
                                                                phi_14583_ = 0f;
                                                            } else {
                                                                if (_e5342_ > 1f) {
                                                                    phi_14582_ = 1f;
                                                                } else {
                                                                    if _e5345_ {
                                                                        phi_14576_ = true;
                                                                    } else {
                                                                        phi_14576_ = (_e5344_ == 0u);
                                                                    }
                                                                    let _e5350_ = phi_14576_;
                                                                    phi_14582_ = bitcast<f32>(select(_e5343_, 0u, _e5350_));
                                                                }
                                                                let _e5354_ = phi_14582_;
                                                                phi_14583_ = _e5354_;
                                                            }
                                                            let _e5356_ = phi_14583_;
                                                            phi_14584_ = _e5356_;
                                                        }
                                                        let _e5370_ = phi_14584_;
                                                        let _e5373_ = (bitcast<f32>(select(_e5284_, 0u, _e5289_)) - (_e5221_ * (_e4152_ * bitcast<f32>(select(_e5300_, 0u, _e5305_)))));
                                                        let _e5379_ = (select(0f, _e5373_, (bitcast<f32>((bitcast<u32>(_e5373_) & 2147483647u)) <= 340282350000000000000000000000000000000f)) * 499.99997f);
                                                        let _e5381_ = select(_e5379_, 0f, (_e5379_ < 0f));
                                                        let _e5383_ = select(_e5381_, 1f, (_e5381_ > 1f));
                                                        let _e5387_ = ((_e5383_ * _e5383_) * (3f - (2f * _e5383_)));
                                                        if (abs(_e5373_) < 1f) {
                                                            phi_14716_ = (1f - (_e5373_ * _e5373_));
                                                        } else {
                                                            phi_14716_ = 0f;
                                                        }
                                                        let _e5393_ = phi_14716_;
                                                        if _e5269_ {
                                                            phi_14724_ = _e5387_;
                                                        } else {
                                                            phi_14724_ = ((_e5220_ * _e5387_) + (_e4228_ * _e5393_));
                                                        }
                                                        let _e5398_ = phi_14724_;
                                                        let _e5405_ = (_e4152_ * ((1f - (_e4228_ * _e5370_)) - (((_e5370_ * _e4190_) * _e5220_) * _e5398_)));
                                                        let _e5406_ = bitcast<u32>(_e5405_);
                                                        let _e5407_ = (_e5406_ & 2139095040u);
                                                        let _e5408_ = (_e5407_ == 2139095040u);
                                                        if _e5408_ {
                                                            if ((_e5406_ & 2147483647u) > 2139095040u) {
                                                                phi_14781_ = f32();
                                                                phi_14782_ = true;
                                                            } else {
                                                                let _e5423_ = ((_e5406_ & 2147483648u) == 0u);
                                                                if _e5423_ {
                                                                    phi_14779_ = 0.999995f;
                                                                } else {
                                                                    phi_14779_ = f32();
                                                                }
                                                                let _e5425_ = phi_14779_;
                                                                phi_14781_ = _e5425_;
                                                                phi_14782_ = select(true, false, _e5423_);
                                                            }
                                                            let _e5428_ = phi_14781_;
                                                            let _e5430_ = phi_14782_;
                                                            if _e5430_ {
                                                                phi_14802_ = -0.999995f;
                                                            } else {
                                                                phi_14802_ = _e5428_;
                                                            }
                                                            let _e5432_ = phi_14802_;
                                                            phi_14861_ = _e5432_;
                                                        } else {
                                                            if (_e5405_ < -0.999995f) {
                                                                phi_14860_ = -0.999995f;
                                                            } else {
                                                                if (_e5405_ > 0.999995f) {
                                                                    phi_14859_ = 0.999995f;
                                                                } else {
                                                                    if _e5408_ {
                                                                        phi_14853_ = true;
                                                                    } else {
                                                                        phi_14853_ = (_e5407_ == 0u);
                                                                    }
                                                                    let _e5413_ = phi_14853_;
                                                                    phi_14859_ = bitcast<f32>(select(_e5406_, 0u, _e5413_));
                                                                }
                                                                let _e5417_ = phi_14859_;
                                                                phi_14860_ = _e5417_;
                                                            }
                                                            let _e5419_ = phi_14860_;
                                                            phi_14861_ = _e5419_;
                                                        }
                                                        let _e5434_ = phi_14861_;
                                                        phi_14864_ = type_29_(bitcast<f32>(select(_e5276_, 0u, _e5281_)), _e5434_);
                                                    } else {
                                                        let _e5170_ = local_29_;
                                                        phi_14864_ = type_29_(_e5170_, 1f);
                                                    }
                                                    let _e5437_ = phi_14864_;
                                                    if _e2358_ {
                                                        if ((bitcast<u32>(_e5437_.member) & 2139095040u) != 2139095040u) {
                                                            let _e5443_ = local_30_;
                                                            let _e5446_ = ((bitcast<u32>(_e5443_) & 2139095040u) != 2139095040u);
                                                            if _e5446_ {
                                                                let _e5447_ = abs(_e5437_.member);
                                                                let _e5449_ = local_31_;
                                                                let _e5450_ = abs(_e5449_);
                                                                let _e5452_ = select(_e5450_, _e5447_, (_e5447_ > _e5450_));
                                                                let _e5454_ = select(1f, _e5452_, (_e5452_ > 1f));
                                                                let _e5456_ = local_32_;
                                                                if ((bitcast<u32>(_e5454_) & 2139095040u) != 2139095040u) {
                                                                    let _e5462_ = (_e5454_ <= 0f);
                                                                    if _e5462_ {
                                                                        phi_14987_ = f32();
                                                                    } else {
                                                                        if (_e5454_ < 0.00001f) {
                                                                            let _e5494_ = (select(0.000000000000000000000001f, _e5454_, (_e5454_ > 0.000000000000000000000001f)) * 18446744000000000000f);
                                                                            if (_e5494_ != _e5494_) {
                                                                                phi_26074_ = true;
                                                                            } else {
                                                                                phi_26074_ = (0.000001f >= _e5494_);
                                                                            }
                                                                            let _e5498_ = phi_26074_;
                                                                            let _e5499_ = select(_e5494_, 0.000001f, _e5498_);
                                                                            let _e5502_ = bitcast<f32>((2129859011u - bitcast<u32>(_e5499_)));
                                                                            let _e5506_ = (_e5502_ + (_e5502_ * (1f - (_e5499_ * _e5502_))));
                                                                            let _e5510_ = (_e5506_ + (_e5506_ * (1f - (_e5499_ * _e5506_))));
                                                                            let _e5516_ = bitcast<u32>(((_e5510_ + (_e5510_ * (1f - (_e5499_ * _e5510_)))) * 18446744000000000000f));
                                                                            let _e5517_ = (_e5516_ & 2139095040u);
                                                                            if (_e5517_ == 2139095040u) {
                                                                                phi_14945_ = true;
                                                                            } else {
                                                                                phi_14945_ = (_e5517_ == 0u);
                                                                            }
                                                                            let _e5521_ = phi_14945_;
                                                                            phi_14986_ = bitcast<f32>(select(_e5516_, 0u, _e5521_));
                                                                        } else {
                                                                            if (_e5454_ != _e5454_) {
                                                                                phi_26014_ = true;
                                                                            } else {
                                                                                phi_26014_ = (0.000001f >= _e5454_);
                                                                            }
                                                                            let _e5467_ = phi_26014_;
                                                                            let _e5468_ = select(_e5454_, 0.000001f, _e5467_);
                                                                            let _e5471_ = bitcast<f32>((2129859011u - bitcast<u32>(_e5468_)));
                                                                            let _e5475_ = (_e5471_ + (_e5471_ * (1f - (_e5468_ * _e5471_))));
                                                                            let _e5479_ = (_e5475_ + (_e5475_ * (1f - (_e5468_ * _e5475_))));
                                                                            let _e5484_ = bitcast<u32>((_e5479_ + (_e5479_ * (1f - (_e5468_ * _e5479_)))));
                                                                            let _e5485_ = (_e5484_ & 2139095040u);
                                                                            if (_e5485_ == 2139095040u) {
                                                                                phi_14980_ = true;
                                                                            } else {
                                                                                phi_14980_ = (_e5485_ == 0u);
                                                                            }
                                                                            let _e5489_ = phi_14980_;
                                                                            phi_14986_ = bitcast<f32>(select(_e5484_, 0u, _e5489_));
                                                                        }
                                                                        let _e5525_ = phi_14986_;
                                                                        phi_14987_ = _e5525_;
                                                                    }
                                                                    let _e5527_ = phi_14987_;
                                                                    phi_14988_ = _e5527_;
                                                                    phi_14989_ = _e5462_;
                                                                } else {
                                                                    phi_14988_ = f32();
                                                                    phi_14989_ = true;
                                                                }
                                                                let _e5529_ = phi_14988_;
                                                                let _e5531_ = phi_14989_;
                                                                phi_14995_ = (abs((_e5437_.member - _e5456_)) * select(_e5529_, 0f, _e5531_));
                                                            } else {
                                                                phi_14995_ = f32();
                                                            }
                                                            let _e5535_ = phi_14995_;
                                                            phi_14997_ = _e5535_;
                                                            phi_14998_ = select(true, false, _e5446_);
                                                        } else {
                                                            phi_14997_ = f32();
                                                            phi_14998_ = true;
                                                        }
                                                        let _e5538_ = phi_14997_;
                                                        let _e5540_ = phi_14998_;
                                                        phi_15003_ = select(_e5538_, 1000000000f, _e5540_);
                                                    } else {
                                                        phi_15003_ = 0f;
                                                    }
                                                    let _e5543_ = phi_15003_;
                                                    let _e5544_ = (_e196_ < 128u);
                                                    if _e5544_ {
                                                        let _e5545_ = (48u + _e197_);
                                                        if (_e5545_ < 256u) {
                                                        } else {
                                                            phi_34919_ = true;
                                                            break;
                                                        }
                                                        aux_scratch[_e5545_] = _e5543_;
                                                    }
                                                    workgroupBarrier();
                                                    if (_e196_ >= 128u) {
                                                        let _e5549_ = (48u + _e197_);
                                                        let _e5550_ = (_e5549_ < 256u);
                                                        if _e5550_ {
                                                        } else {
                                                            phi_34919_ = true;
                                                            break;
                                                        }
                                                        let _e5552_ = aux_scratch[_e5549_];
                                                        if _e5550_ {
                                                        } else {
                                                            phi_34919_ = true;
                                                            break;
                                                        }
                                                        aux_scratch[_e5549_] = select(_e5552_, _e5543_, (_e5543_ > _e5552_));
                                                    }
                                                    workgroupBarrier();
                                                    phi_15041_ = 64u;
                                                    loop {
                                                        let _e5556_ = phi_15041_;
                                                        let _e5557_ = (_e5556_ > 0u);
                                                        if _e5557_ {
                                                            if (_e197_ < _e5556_) {
                                                                if _e5544_ {
                                                                    let _e5559_ = (48u + _e197_);
                                                                    let _e5560_ = (_e5559_ < 256u);
                                                                    if _e5560_ {
                                                                    } else {
                                                                        phi_34740_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5562_ = aux_scratch[_e5559_];
                                                                    let _e5563_ = (_e5559_ + _e5556_);
                                                                    if (_e5563_ < 256u) {
                                                                    } else {
                                                                        phi_34740_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5566_ = aux_scratch[_e5563_];
                                                                    if _e5560_ {
                                                                    } else {
                                                                        phi_34740_ = true;
                                                                        break;
                                                                    }
                                                                    aux_scratch[_e5559_] = select(_e5562_, _e5566_, (_e5566_ > _e5562_));
                                                                }
                                                            }
                                                            workgroupBarrier();
                                                            phi_15042_ = (_e5556_ >> bitcast<u32>(1i));
                                                        } else {
                                                            phi_15042_ = u32();
                                                        }
                                                        let _e5572_ = phi_15042_;
                                                        phi_15041_ = _e5572_;
                                                        phi_34740_ = _e5161_;
                                                        if !(_e5557_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e5575_ = phi_34740_;
                                                    phi_34919_ = _e5575_;
                                                    if _e5575_ {
                                                        break;
                                                    }
                                                    let _e5577_ = aux_scratch[48];
                                                    workgroupBarrier();
                                                    if (_e5577_ > 0.0000005f) {
                                                        if (_e196_ < 2u) {
                                                            let _e5632_ = (_e196_ == 1u);
                                                            let _e5633_ = select(0u, 2u, _e5632_);
                                                            if _e5632_ {
                                                                phi_15121_ = (20u + _e4086_.member_1_);
                                                            } else {
                                                                phi_15121_ = (16u + _e4086_.member_1_);
                                                            }
                                                            let _e5638_ = phi_15121_;
                                                            let _e5639_ = (_e5638_ < 256u);
                                                            if _e5639_ {
                                                            } else {
                                                                phi_34919_ = true;
                                                                break;
                                                            }
                                                            let _e5641_ = aux_scratch[_e5638_];
                                                            phi_15131_ = type_15_(0u, _e2356_);
                                                            phi_15134_ = _e5641_;
                                                            loop {
                                                                let _e5644_ = phi_15131_;
                                                                let _e5646_ = phi_15134_;
                                                                local_33_ = _e5646_;
                                                                if (_e5644_.member < _e5644_.member_1_) {
                                                                    phi_15132_ = type_15_((_e5644_.member + 1u), _e5644_.member_1_);
                                                                    phi_15157_ = type_15_(1u, _e5644_.member);
                                                                } else {
                                                                    phi_15132_ = _e5644_;
                                                                    phi_15157_ = type_15_(0u, u32());
                                                                }
                                                                let _e5659_ = phi_15132_;
                                                                let _e5661_ = phi_15157_;
                                                                let _e5665_ = (bitcast<i32>(_e5661_.member) != 0i);
                                                                if _e5665_ {
                                                                    let _e5667_ = (_e4086_.member_1_ * 4u);
                                                                    let _e5670_ = ((_e5661_.member_1_ & 127u) & 127u);
                                                                    let _e5671_ = (((_e5667_ + _e5633_) * 128u) + _e5670_);
                                                                    if (_e5671_ < 2048u) {
                                                                    } else {
                                                                        phi_34868_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5674_ = lane_buf[_e5671_];
                                                                    let _e5677_ = (((_e5667_ + (_e5633_ + 1u)) * 128u) + _e5670_);
                                                                    let _e5678_ = (_e5677_ < 2048u);
                                                                    if _e5678_ {
                                                                    } else {
                                                                        phi_34868_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5680_ = lane_buf[_e5677_];
                                                                    let _e5683_ = bitcast<u32>((_e4229_ * _e5680_));
                                                                    let _e5684_ = (_e5683_ & 2139095040u);
                                                                    if (_e5684_ == 2139095040u) {
                                                                        phi_15202_ = true;
                                                                    } else {
                                                                        phi_15202_ = (_e5684_ == 0u);
                                                                    }
                                                                    let _e5688_ = phi_15202_;
                                                                    let _e5693_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e5683_, 0u, _e5688_))) & 2147483647u));
                                                                    if (_e5693_ != _e5693_) {
                                                                        phi_26134_ = true;
                                                                    } else {
                                                                        phi_26134_ = (1000000000000000000f <= _e5693_);
                                                                    }
                                                                    let _e5697_ = phi_26134_;
                                                                    let _e5701_ = select((_e4209_ * select(_e5693_, 1000000000000000000f, _e5697_)), 0f, (_e4209_ <= 0f));
                                                                    let _e5702_ = (1f + _e5701_);
                                                                    let _e5705_ = bitcast<f32>((2129859011u - bitcast<u32>(_e5702_)));
                                                                    let _e5709_ = (_e5705_ + (_e5705_ * (1f - (_e5702_ * _e5705_))));
                                                                    let _e5717_ = (1f - (_e4171_ * select((_e5709_ + (_e5709_ * (1f - (_e5702_ * _e5709_)))), 1f, (_e5701_ <= 0f))));
                                                                    if (_e5717_ != _e5717_) {
                                                                        phi_26194_ = true;
                                                                    } else {
                                                                        phi_26194_ = (0f >= _e5717_);
                                                                    }
                                                                    let _e5721_ = phi_26194_;
                                                                    let _e5722_ = select(_e5717_, 0f, _e5721_);
                                                                    if (_e5722_ != _e5722_) {
                                                                        phi_26254_ = true;
                                                                    } else {
                                                                        phi_26254_ = (1f <= _e5722_);
                                                                    }
                                                                    let _e5726_ = phi_26254_;
                                                                    let _e5727_ = select(_e5722_, 1f, _e5726_);
                                                                    let _e5728_ = (_e4152_ * _e5646_);
                                                                    let _e5729_ = (1f - _e4228_);
                                                                    let _e5732_ = ((_e4236_ * _e5674_) - ((_e4190_ * _e5729_) * _e5728_));
                                                                    if (_e5732_ != _e5732_) {
                                                                        phi_26314_ = true;
                                                                    } else {
                                                                        phi_26314_ = (-1f >= _e5732_);
                                                                    }
                                                                    let _e5736_ = phi_26314_;
                                                                    let _e5737_ = select(_e5732_, -1f, _e5736_);
                                                                    if (_e5737_ != _e5737_) {
                                                                        phi_26374_ = true;
                                                                    } else {
                                                                        phi_26374_ = (1f <= _e5737_);
                                                                    }
                                                                    let _e5741_ = phi_26374_;
                                                                    let _e5742_ = select(_e5737_, 1f, _e5741_);
                                                                    let _e5751_ = select(0f, _e5732_, (bitcast<f32>((bitcast<u32>(_e5732_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                                    let _e5752_ = (_e5751_ * 499.99997f);
                                                                    if (_e5752_ != _e5752_) {
                                                                        phi_26434_ = true;
                                                                    } else {
                                                                        phi_26434_ = (0f >= _e5752_);
                                                                    }
                                                                    let _e5756_ = phi_26434_;
                                                                    let _e5757_ = select(_e5752_, 0f, _e5756_);
                                                                    if (_e5757_ != _e5757_) {
                                                                        phi_26494_ = true;
                                                                    } else {
                                                                        phi_26494_ = (1f <= _e5757_);
                                                                    }
                                                                    let _e5761_ = phi_26494_;
                                                                    let _e5762_ = select(_e5757_, 1f, _e5761_);
                                                                    let _e5768_ = (_e5751_ - 0.002f);
                                                                    if (_e5768_ != _e5768_) {
                                                                        phi_26554_ = true;
                                                                    } else {
                                                                        phi_26554_ = (0f >= _e5768_);
                                                                    }
                                                                    let _e5772_ = phi_26554_;
                                                                    let _e5774_ = ((0.001f * (((_e5762_ * _e5762_) * _e5762_) * (2f - _e5762_))) + select(_e5768_, 0f, _e5772_));
                                                                    let _e5785_ = bitcast<u32>((((1f - (_e4228_ * _e5727_)) * _e5728_) + (_e5727_ * select(((_e5729_ * _e5774_) + (_e4228_ * (_e5742_ * (1f - (0.33333334f * (_e5742_ * _e5742_)))))), _e5774_, (_e4228_ <= 0f)))));
                                                                    let _e5786_ = (_e5785_ & 2139095040u);
                                                                    if (_e5786_ == 2139095040u) {
                                                                        phi_15651_ = true;
                                                                    } else {
                                                                        phi_15651_ = (_e5786_ == 0u);
                                                                    }
                                                                    let _e5790_ = phi_15651_;
                                                                    let _e5792_ = bitcast<f32>(select(_e5785_, 0u, _e5790_));
                                                                    if _e5678_ {
                                                                    } else {
                                                                        phi_34868_ = true;
                                                                        break;
                                                                    }
                                                                    lane_buf[_e5677_] = _e5792_;
                                                                    phi_15135_ = _e5792_;
                                                                } else {
                                                                    phi_15135_ = f32();
                                                                }
                                                                let _e5794_ = phi_15135_;
                                                                phi_15131_ = _e5659_;
                                                                phi_15134_ = _e5794_;
                                                                phi_34868_ = _e5575_;
                                                                if !(_e5665_) {
                                                                    break;
                                                                }
                                                            }
                                                            let _e5797_ = phi_34868_;
                                                            phi_34919_ = _e5797_;
                                                            if _e5797_ {
                                                                break;
                                                            }
                                                            let _e5799_ = local_33_;
                                                            let _e5800_ = bitcast<u32>(_e5799_);
                                                            let _e5801_ = (_e5800_ & 2139095040u);
                                                            if (_e5801_ == 2139095040u) {
                                                                phi_15709_ = true;
                                                            } else {
                                                                phi_15709_ = (_e5801_ == 0u);
                                                            }
                                                            let _e5805_ = phi_15709_;
                                                            if _e5639_ {
                                                            } else {
                                                                phi_34919_ = true;
                                                                break;
                                                            }
                                                            aux_scratch[_e5638_] = bitcast<f32>(select(_e5800_, 0u, _e5805_));
                                                            phi_34931_ = _e5797_;
                                                        } else {
                                                            phi_34931_ = _e5575_;
                                                        }
                                                        let _e5809_ = phi_34931_;
                                                        workgroupBarrier();
                                                        phi_34922_ = _e5809_;
                                                    } else {
                                                        workgroupBarrier();
                                                        if _e5544_ {
                                                            if _e2358_ {
                                                                let _e5579_ = (512u + _e197_);
                                                                if (_e5579_ < 1536u) {
                                                                } else {
                                                                    phi_34919_ = true;
                                                                    break;
                                                                }
                                                                let _e5582_ = scan_scratch[_e5579_];
                                                                let _e5583_ = (_e4086_.member_1_ * 4u);
                                                                let _e5586_ = (_e197_ & 127u);
                                                                let _e5587_ = (((_e5583_ + 1u) * 128u) + _e5586_);
                                                                if (_e5587_ < 2048u) {
                                                                } else {
                                                                    phi_34919_ = true;
                                                                    break;
                                                                }
                                                                lane_buf[_e5587_] = _e5582_;
                                                                let _e5590_ = (640u + _e197_);
                                                                if (_e5590_ < 1536u) {
                                                                } else {
                                                                    phi_34919_ = true;
                                                                    break;
                                                                }
                                                                let _e5593_ = scan_scratch[_e5590_];
                                                                let _e5596_ = (((_e5583_ + 3u) * 128u) + _e5586_);
                                                                if (_e5596_ < 2048u) {
                                                                } else {
                                                                    phi_34919_ = true;
                                                                    break;
                                                                }
                                                                lane_buf[_e5596_] = _e5593_;
                                                            }
                                                        }
                                                        if _e1779_ {
                                                            if _e2357_ {
                                                                let _e5600_ = ((_e2356_ - 1u) & 127u);
                                                                let _e5601_ = (512u + _e5600_);
                                                                if (_e5601_ < 1536u) {
                                                                } else {
                                                                    phi_34919_ = true;
                                                                    break;
                                                                }
                                                                let _e5604_ = scan_scratch[_e5601_];
                                                                let _e5605_ = bitcast<u32>(_e5604_);
                                                                let _e5606_ = (_e5605_ & 2139095040u);
                                                                if (_e5606_ == 2139095040u) {
                                                                    phi_15794_ = true;
                                                                } else {
                                                                    phi_15794_ = (_e5606_ == 0u);
                                                                }
                                                                let _e5610_ = phi_15794_;
                                                                let _e5613_ = (16u + _e4086_.member_1_);
                                                                if (_e5613_ < 256u) {
                                                                } else {
                                                                    phi_34919_ = true;
                                                                    break;
                                                                }
                                                                aux_scratch[_e5613_] = bitcast<f32>(select(_e5605_, 0u, _e5610_));
                                                                let _e5616_ = (640u + _e5600_);
                                                                if (_e5616_ < 1536u) {
                                                                } else {
                                                                    phi_34919_ = true;
                                                                    break;
                                                                }
                                                                let _e5619_ = scan_scratch[_e5616_];
                                                                let _e5620_ = bitcast<u32>(_e5619_);
                                                                let _e5621_ = (_e5620_ & 2139095040u);
                                                                if (_e5621_ == 2139095040u) {
                                                                    phi_15825_ = true;
                                                                } else {
                                                                    phi_15825_ = (_e5621_ == 0u);
                                                                }
                                                                let _e5625_ = phi_15825_;
                                                                let _e5628_ = (20u + _e4086_.member_1_);
                                                                if (_e5628_ < 256u) {
                                                                } else {
                                                                    phi_34919_ = true;
                                                                    break;
                                                                }
                                                                aux_scratch[_e5628_] = bitcast<f32>(select(_e5620_, 0u, _e5625_));
                                                            }
                                                        }
                                                        workgroupBarrier();
                                                        phi_34922_ = _e5575_;
                                                    }
                                                    let _e5811_ = phi_34922_;
                                                    phi_34921_ = _e5811_;
                                                }
                                                let _e5813_ = phi_34921_;
                                                phi_34920_ = _e5813_;
                                            } else {
                                                phi_34920_ = _e4069_;
                                            }
                                            let _e5815_ = phi_34920_;
                                            phi_34478_ = _e5815_;
                                            phi_9824_ = _e4084_;
                                            phi_34919_ = _e5815_;
                                            if !(_e4090_) {
                                                break;
                                            }
                                        }
                                        let _e5818_ = phi_34919_;
                                        phi_36224_ = _e5818_;
                                        if _e5818_ {
                                            break;
                                        }
                                        phi_34938_ = _e5818_;
                                    } else {
                                        if (_e196_ < 8u) {
                                            let _e3736_ = (_e196_ >> bitcast<u32>(1i));
                                            let _e3738_ = ((_e196_ & 1u) != 0u);
                                            let _e3739_ = (_e3736_ & 3u);
                                            switch bitcast<i32>(_e3739_) {
                                                case 0: {
                                                    phi_15861_ = _e437_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_15861_ = _e437_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_15861_ = _e437_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_15861_ = _e437_.w;
                                                    break;
                                                }
                                            }
                                            let _e3746_ = phi_15861_;
                                            switch bitcast<i32>(_e3739_) {
                                                case 0: {
                                                    phi_15872_ = _e395_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_15872_ = _e395_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_15872_ = _e395_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_15872_ = _e395_.w;
                                                    break;
                                                }
                                            }
                                            let _e3753_ = phi_15872_;
                                            switch bitcast<i32>(_e3739_) {
                                                case 0: {
                                                    phi_15883_ = _e402_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_15883_ = _e402_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_15883_ = _e402_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_15883_ = _e402_.w;
                                                    break;
                                                }
                                            }
                                            let _e3760_ = phi_15883_;
                                            switch bitcast<i32>(_e3739_) {
                                                case 0: {
                                                    phi_15894_ = _e409_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_15894_ = _e409_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_15894_ = _e409_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_15894_ = _e409_.w;
                                                    break;
                                                }
                                            }
                                            let _e3767_ = phi_15894_;
                                            switch bitcast<i32>(_e3739_) {
                                                case 0: {
                                                    phi_15905_ = _e416_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_15905_ = _e416_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_15905_ = _e416_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_15905_ = _e416_.w;
                                                    break;
                                                }
                                            }
                                            let _e3774_ = phi_15905_;
                                            switch bitcast<i32>(_e3739_) {
                                                case 0: {
                                                    phi_15916_ = _e423_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_15916_ = _e423_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_15916_ = _e423_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_15916_ = _e423_.w;
                                                    break;
                                                }
                                            }
                                            let _e3781_ = phi_15916_;
                                            let _e3782_ = bitcast<u32>(_e3753_);
                                            let _e3783_ = (_e3782_ & 2139095040u);
                                            if (_e3783_ != 2139095040u) {
                                                if (_e3753_ <= 0f) {
                                                    phi_16100_ = 0f;
                                                } else {
                                                    if (_e3753_ >= 0.999995f) {
                                                        phi_16099_ = 0.999995f;
                                                    } else {
                                                        if (_e3783_ == 2139095040u) {
                                                            phi_16093_ = true;
                                                        } else {
                                                            phi_16093_ = (_e3783_ == 0u);
                                                        }
                                                        let _e3792_ = phi_16093_;
                                                        phi_16099_ = bitcast<f32>(select(_e3782_, 0u, _e3792_));
                                                    }
                                                    let _e3796_ = phi_16099_;
                                                    phi_16100_ = _e3796_;
                                                }
                                                let _e3798_ = phi_16100_;
                                                phi_16107_ = _e3798_;
                                            } else {
                                                phi_16107_ = select(0f, 0.999995f, (_e3782_ == 2139095040u));
                                            }
                                            let _e3800_ = phi_16107_;
                                            let _e3801_ = bitcast<u32>(_e3760_);
                                            let _e3802_ = (_e3801_ & 2139095040u);
                                            if (_e3802_ != 2139095040u) {
                                                if (_e3760_ <= 0f) {
                                                    phi_16139_ = 0f;
                                                } else {
                                                    if (_e3760_ >= 1f) {
                                                        phi_16138_ = 1f;
                                                    } else {
                                                        if (_e3802_ == 2139095040u) {
                                                            phi_16132_ = true;
                                                        } else {
                                                            phi_16132_ = (_e3802_ == 0u);
                                                        }
                                                        let _e3811_ = phi_16132_;
                                                        phi_16138_ = bitcast<f32>(select(_e3801_, 0u, _e3811_));
                                                    }
                                                    let _e3815_ = phi_16138_;
                                                    phi_16139_ = _e3815_;
                                                }
                                                let _e3817_ = phi_16139_;
                                                phi_16146_ = _e3817_;
                                            } else {
                                                phi_16146_ = select(0f, 1f, (_e3801_ == 2139095040u));
                                            }
                                            let _e3819_ = phi_16146_;
                                            let _e3820_ = bitcast<u32>(_e3767_);
                                            let _e3821_ = (_e3820_ & 2139095040u);
                                            if (_e3821_ != 2139095040u) {
                                                if (_e3767_ <= 0f) {
                                                    phi_16178_ = 0f;
                                                } else {
                                                    if (_e3767_ >= 1f) {
                                                        phi_16177_ = 1f;
                                                    } else {
                                                        if (_e3821_ == 2139095040u) {
                                                            phi_16171_ = true;
                                                        } else {
                                                            phi_16171_ = (_e3821_ == 0u);
                                                        }
                                                        let _e3830_ = phi_16171_;
                                                        phi_16177_ = bitcast<f32>(select(_e3820_, 0u, _e3830_));
                                                    }
                                                    let _e3834_ = phi_16177_;
                                                    phi_16178_ = _e3834_;
                                                }
                                                let _e3836_ = phi_16178_;
                                                phi_16185_ = _e3836_;
                                            } else {
                                                phi_16185_ = select(0f, 1f, (_e3820_ == 2139095040u));
                                            }
                                            let _e3838_ = phi_16185_;
                                            let _e3839_ = bitcast<u32>(_e3774_);
                                            let _e3840_ = (_e3839_ & 2139095040u);
                                            if (_e3840_ != 2139095040u) {
                                                if (_e3774_ <= 0f) {
                                                    phi_16217_ = 0f;
                                                } else {
                                                    if (_e3774_ >= 64f) {
                                                        phi_16216_ = 64f;
                                                    } else {
                                                        if (_e3840_ == 2139095040u) {
                                                            phi_16210_ = true;
                                                        } else {
                                                            phi_16210_ = (_e3840_ == 0u);
                                                        }
                                                        let _e3849_ = phi_16210_;
                                                        phi_16216_ = bitcast<f32>(select(_e3839_, 0u, _e3849_));
                                                    }
                                                    let _e3853_ = phi_16216_;
                                                    phi_16217_ = _e3853_;
                                                }
                                                let _e3855_ = phi_16217_;
                                                phi_16224_ = _e3855_;
                                            } else {
                                                phi_16224_ = select(0f, 64f, (_e3839_ == 2139095040u));
                                            }
                                            let _e3857_ = phi_16224_;
                                            let _e3858_ = bitcast<u32>(_e3781_);
                                            let _e3859_ = (_e3858_ & 2139095040u);
                                            if (_e3859_ != 2139095040u) {
                                                if (_e3781_ <= 0f) {
                                                    phi_16256_ = 0f;
                                                } else {
                                                    if (_e3781_ >= 1f) {
                                                        phi_16255_ = 1f;
                                                    } else {
                                                        if (_e3859_ == 2139095040u) {
                                                            phi_16249_ = true;
                                                        } else {
                                                            phi_16249_ = (_e3859_ == 0u);
                                                        }
                                                        let _e3868_ = phi_16249_;
                                                        phi_16255_ = bitcast<f32>(select(_e3858_, 0u, _e3868_));
                                                    }
                                                    let _e3872_ = phi_16255_;
                                                    phi_16256_ = _e3872_;
                                                }
                                                let _e3874_ = phi_16256_;
                                                phi_16263_ = _e3874_;
                                            } else {
                                                phi_16263_ = select(0f, 1f, (_e3858_ == 2139095040u));
                                            }
                                            let _e3876_ = phi_16263_;
                                            switch bitcast<i32>(_e3739_) {
                                                case 0: {
                                                    phi_16380_ = _e451_.x;
                                                    break;
                                                }
                                                case 1: {
                                                    phi_16380_ = _e451_.y;
                                                    break;
                                                }
                                                case 2: {
                                                    phi_16380_ = _e451_.z;
                                                    break;
                                                }
                                                default: {
                                                    phi_16380_ = _e451_.w;
                                                    break;
                                                }
                                            }
                                            let _e3884_ = phi_16380_;
                                            if (_e3838_ == 0f) {
                                                phi_16880_ = true;
                                            } else {
                                                phi_16880_ = (_e3876_ >= 1f);
                                            }
                                            let _e3888_ = phi_16880_;
                                            if _e3888_ {
                                                phi_34940_ = _e3733_;
                                            } else {
                                                let _e3889_ = select(0u, 2u, _e3738_);
                                                if _e3738_ {
                                                    phi_16906_ = (20u + _e3736_);
                                                } else {
                                                    phi_16906_ = (16u + _e3736_);
                                                }
                                                let _e3894_ = phi_16906_;
                                                let _e3895_ = (_e3894_ < 256u);
                                                if _e3895_ {
                                                } else {
                                                    phi_36224_ = true;
                                                    break;
                                                }
                                                let _e3897_ = aux_scratch[_e3894_];
                                                phi_16916_ = type_15_(0u, _e2356_);
                                                phi_16919_ = _e3897_;
                                                loop {
                                                    let _e3900_ = phi_16916_;
                                                    let _e3902_ = phi_16919_;
                                                    local_26_ = _e3902_;
                                                    if (_e3900_.member < _e3900_.member_1_) {
                                                        phi_16917_ = type_15_((_e3900_.member + 1u), _e3900_.member_1_);
                                                        phi_16942_ = type_15_(1u, _e3900_.member);
                                                    } else {
                                                        phi_16917_ = _e3900_;
                                                        phi_16942_ = type_15_(0u, u32());
                                                    }
                                                    let _e3915_ = phi_16917_;
                                                    let _e3917_ = phi_16942_;
                                                    let _e3921_ = (bitcast<i32>(_e3917_.member) != 0i);
                                                    if _e3921_ {
                                                        let _e3923_ = (_e3736_ * 4u);
                                                        let _e3926_ = ((_e3917_.member_1_ & 127u) & 127u);
                                                        let _e3927_ = (((_e3923_ + _e3889_) * 128u) + _e3926_);
                                                        if (_e3927_ < 2048u) {
                                                        } else {
                                                            phi_34345_ = true;
                                                            break;
                                                        }
                                                        let _e3930_ = lane_buf[_e3927_];
                                                        let _e3933_ = (((_e3923_ + (_e3889_ + 1u)) * 128u) + _e3926_);
                                                        let _e3934_ = (_e3933_ < 2048u);
                                                        if _e3934_ {
                                                        } else {
                                                            phi_34345_ = true;
                                                            break;
                                                        }
                                                        let _e3936_ = lane_buf[_e3933_];
                                                        let _e3939_ = bitcast<u32>(((_e3746_ + _e3746_) * _e3936_));
                                                        let _e3940_ = (_e3939_ & 2139095040u);
                                                        if (_e3940_ == 2139095040u) {
                                                            phi_16987_ = true;
                                                        } else {
                                                            phi_16987_ = (_e3940_ == 0u);
                                                        }
                                                        let _e3944_ = phi_16987_;
                                                        let _e3949_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e3939_, 0u, _e3944_))) & 2147483647u));
                                                        if (_e3949_ != _e3949_) {
                                                            phi_23764_ = true;
                                                        } else {
                                                            phi_23764_ = (1000000000000000000f <= _e3949_);
                                                        }
                                                        let _e3953_ = phi_23764_;
                                                        let _e3957_ = select((_e3857_ * select(_e3949_, 1000000000000000000f, _e3953_)), 0f, (_e3857_ <= 0f));
                                                        let _e3958_ = (1f + _e3957_);
                                                        let _e3961_ = bitcast<f32>((2129859011u - bitcast<u32>(_e3958_)));
                                                        let _e3965_ = (_e3961_ + (_e3961_ * (1f - (_e3958_ * _e3961_))));
                                                        let _e3973_ = (1f - (_e3819_ * select((_e3965_ + (_e3965_ * (1f - (_e3958_ * _e3965_)))), 1f, (_e3957_ <= 0f))));
                                                        if (_e3973_ != _e3973_) {
                                                            phi_23824_ = true;
                                                        } else {
                                                            phi_23824_ = (0f >= _e3973_);
                                                        }
                                                        let _e3977_ = phi_23824_;
                                                        let _e3978_ = select(_e3973_, 0f, _e3977_);
                                                        if (_e3978_ != _e3978_) {
                                                            phi_23884_ = true;
                                                        } else {
                                                            phi_23884_ = (1f <= _e3978_);
                                                        }
                                                        let _e3982_ = phi_23884_;
                                                        let _e3983_ = select(_e3978_, 1f, _e3982_);
                                                        let _e3984_ = (_e3800_ * _e3902_);
                                                        let _e3985_ = (1f - _e3876_);
                                                        let _e3988_ = ((_e3884_ * _e3930_) - ((_e3838_ * _e3985_) * _e3984_));
                                                        if (_e3988_ != _e3988_) {
                                                            phi_23944_ = true;
                                                        } else {
                                                            phi_23944_ = (-1f >= _e3988_);
                                                        }
                                                        let _e3992_ = phi_23944_;
                                                        let _e3993_ = select(_e3988_, -1f, _e3992_);
                                                        if (_e3993_ != _e3993_) {
                                                            phi_24004_ = true;
                                                        } else {
                                                            phi_24004_ = (1f <= _e3993_);
                                                        }
                                                        let _e3997_ = phi_24004_;
                                                        let _e3998_ = select(_e3993_, 1f, _e3997_);
                                                        let _e4007_ = select(0f, _e3988_, (bitcast<f32>((bitcast<u32>(_e3988_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                        let _e4008_ = (_e4007_ * 499.99997f);
                                                        if (_e4008_ != _e4008_) {
                                                            phi_24064_ = true;
                                                        } else {
                                                            phi_24064_ = (0f >= _e4008_);
                                                        }
                                                        let _e4012_ = phi_24064_;
                                                        let _e4013_ = select(_e4008_, 0f, _e4012_);
                                                        if (_e4013_ != _e4013_) {
                                                            phi_24124_ = true;
                                                        } else {
                                                            phi_24124_ = (1f <= _e4013_);
                                                        }
                                                        let _e4017_ = phi_24124_;
                                                        let _e4018_ = select(_e4013_, 1f, _e4017_);
                                                        let _e4024_ = (_e4007_ - 0.002f);
                                                        if (_e4024_ != _e4024_) {
                                                            phi_24184_ = true;
                                                        } else {
                                                            phi_24184_ = (0f >= _e4024_);
                                                        }
                                                        let _e4028_ = phi_24184_;
                                                        let _e4030_ = ((0.001f * (((_e4018_ * _e4018_) * _e4018_) * (2f - _e4018_))) + select(_e4024_, 0f, _e4028_));
                                                        let _e4041_ = bitcast<u32>((((1f - (_e3876_ * _e3983_)) * _e3984_) + (_e3983_ * select(((_e3985_ * _e4030_) + (_e3876_ * (_e3998_ * (1f - (0.33333334f * (_e3998_ * _e3998_)))))), _e4030_, (_e3876_ <= 0f)))));
                                                        let _e4042_ = (_e4041_ & 2139095040u);
                                                        if (_e4042_ == 2139095040u) {
                                                            phi_17436_ = true;
                                                        } else {
                                                            phi_17436_ = (_e4042_ == 0u);
                                                        }
                                                        let _e4046_ = phi_17436_;
                                                        let _e4048_ = bitcast<f32>(select(_e4041_, 0u, _e4046_));
                                                        if _e3934_ {
                                                        } else {
                                                            phi_34345_ = true;
                                                            break;
                                                        }
                                                        lane_buf[_e3933_] = _e4048_;
                                                        phi_16920_ = _e4048_;
                                                    } else {
                                                        phi_16920_ = f32();
                                                    }
                                                    let _e4050_ = phi_16920_;
                                                    phi_16916_ = _e3915_;
                                                    phi_16919_ = _e4050_;
                                                    phi_34345_ = _e3733_;
                                                    if !(_e3921_) {
                                                        break;
                                                    }
                                                }
                                                let _e4053_ = phi_34345_;
                                                phi_36224_ = _e4053_;
                                                if _e4053_ {
                                                    break;
                                                }
                                                let _e4055_ = local_26_;
                                                let _e4056_ = bitcast<u32>(_e4055_);
                                                let _e4057_ = (_e4056_ & 2139095040u);
                                                if (_e4057_ == 2139095040u) {
                                                    phi_17494_ = true;
                                                } else {
                                                    phi_17494_ = (_e4057_ == 0u);
                                                }
                                                let _e4061_ = phi_17494_;
                                                if _e3895_ {
                                                } else {
                                                    phi_36224_ = true;
                                                    break;
                                                }
                                                aux_scratch[_e3894_] = bitcast<f32>(select(_e4056_, 0u, _e4061_));
                                                phi_34940_ = _e4053_;
                                            }
                                            let _e4065_ = phi_34940_;
                                            phi_34939_ = _e4065_;
                                        } else {
                                            phi_34939_ = _e3733_;
                                        }
                                        let _e4067_ = phi_34939_;
                                        workgroupBarrier();
                                        phi_34938_ = _e4067_;
                                    }
                                    let _e5820_ = phi_34938_;
                                    let _e5821_ = (_e196_ < 128u);
                                    if _e5821_ {
                                        if _e2358_ {
                                            local_13_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            local_14_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            local_15_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            local_16_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            phi_17531_ = type_15_(0u, 4u);
                                            loop {
                                                let _e5823_ = phi_17531_;
                                                if (_e5823_.member < _e5823_.member_1_) {
                                                    phi_17532_ = type_15_((_e5823_.member + 1u), _e5823_.member_1_);
                                                    phi_17555_ = type_15_(1u, _e5823_.member);
                                                } else {
                                                    phi_17532_ = _e5823_;
                                                    phi_17555_ = type_15_(0u, u32());
                                                }
                                                let _e5836_ = phi_17532_;
                                                let _e5838_ = phi_17555_;
                                                let _e5842_ = (bitcast<i32>(_e5838_.member) != 0i);
                                                if _e5842_ {
                                                    let _e5843_ = (_e5838_.member_1_ * 4u);
                                                    let _e5845_ = (_e197_ & 127u);
                                                    let _e5846_ = ((_e5838_.member_1_ * 512u) + _e5845_);
                                                    if (_e5846_ < 2048u) {
                                                    } else {
                                                        phi_34934_ = true;
                                                        break;
                                                    }
                                                    let _e5849_ = lane_buf[_e5846_];
                                                    let _e5850_ = (_e5838_.member_1_ < 4u);
                                                    if _e5850_ {
                                                    } else {
                                                        phi_34934_ = true;
                                                        break;
                                                    }
                                                    local_13_[_e5838_.member_1_] = _e5849_;
                                                    let _e5854_ = (((_e5843_ + 1u) * 128u) + _e5845_);
                                                    if (_e5854_ < 2048u) {
                                                    } else {
                                                        phi_34934_ = true;
                                                        break;
                                                    }
                                                    let _e5857_ = lane_buf[_e5854_];
                                                    if _e5850_ {
                                                    } else {
                                                        phi_34934_ = true;
                                                        break;
                                                    }
                                                    local_15_[_e5838_.member_1_] = _e5857_;
                                                    let _e5861_ = (((_e5843_ + 2u) * 128u) + _e5845_);
                                                    if (_e5861_ < 2048u) {
                                                    } else {
                                                        phi_34934_ = true;
                                                        break;
                                                    }
                                                    let _e5864_ = lane_buf[_e5861_];
                                                    if _e5850_ {
                                                    } else {
                                                        phi_34934_ = true;
                                                        break;
                                                    }
                                                    local_14_[_e5838_.member_1_] = _e5864_;
                                                    let _e5868_ = (((_e5843_ + 3u) * 128u) + _e5845_);
                                                    if (_e5868_ < 2048u) {
                                                    } else {
                                                        phi_34934_ = true;
                                                        break;
                                                    }
                                                    let _e5871_ = lane_buf[_e5868_];
                                                    if _e5850_ {
                                                    } else {
                                                        phi_34934_ = true;
                                                        break;
                                                    }
                                                    local_16_[_e5838_.member_1_] = _e5871_;
                                                }
                                                phi_17531_ = _e5836_;
                                                phi_34934_ = _e5820_;
                                                if !(_e5842_) {
                                                    break;
                                                }
                                            }
                                            let _e5875_ = phi_34934_;
                                            phi_36224_ = _e5875_;
                                            if _e5875_ {
                                                break;
                                            }
                                            let _e5876_ = local_13_;
                                            let _e5883_ = local_14_;
                                            let _e5890_ = local_15_;
                                            let _e5895_ = local_16_;
                                            let _e5904_ = (0.5f * (_e5890_[0] + _e5895_[0]));
                                            let _e5905_ = (0.5f * (_e5890_[1] + _e5895_[1]));
                                            let _e5906_ = (0.5f * (_e5890_[2] + _e5895_[2]));
                                            let _e5907_ = (0.5f * (_e5890_[3] + _e5895_[3]));
                                            let _e5913_ = (_e5890_[0] + (_e548_ * (_e5904_ - _e5890_[0])));
                                            let _e5915_ = (_e5890_[1] + (_e568_ * (_e5905_ - _e5890_[1])));
                                            let _e5917_ = (_e5890_[2] + (_e588_ * (_e5906_ - _e5890_[2])));
                                            let _e5919_ = (_e5890_[3] + (_e608_ * (_e5907_ - _e5890_[3])));
                                            let _e5926_ = (_e5895_[0] + (_e548_ * (_e5904_ - _e5895_[0])));
                                            let _e5928_ = (_e5895_[1] + (_e568_ * (_e5905_ - _e5895_[1])));
                                            let _e5930_ = (_e5895_[2] + (_e588_ * (_e5906_ - _e5895_[2])));
                                            let _e5932_ = (_e5895_[3] + (_e608_ * (_e5907_ - _e5895_[3])));
                                            let _e5949_ = select(0f, _e458_.x, (bitcast<f32>((bitcast<u32>(_e458_.x) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e5951_ = select(0f, _e458_.y, (bitcast<f32>((bitcast<u32>(_e458_.y) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e5953_ = select(0f, _e458_.z, (bitcast<f32>((bitcast<u32>(_e458_.z) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e5955_ = select(0f, _e458_.w, (bitcast<f32>((bitcast<u32>(_e458_.w) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e5956_ = (_e5949_ != _e5949_);
                                            if _e5956_ {
                                                phi_26614_ = true;
                                            } else {
                                                phi_26614_ = (0f >= _e5949_);
                                            }
                                            let _e5959_ = phi_26614_;
                                            let _e5960_ = select(_e5949_, 0f, _e5959_);
                                            let _e5961_ = (_e5951_ != _e5951_);
                                            if _e5961_ {
                                                phi_26629_ = true;
                                            } else {
                                                phi_26629_ = (0f >= _e5951_);
                                            }
                                            let _e5964_ = phi_26629_;
                                            let _e5965_ = select(_e5951_, 0f, _e5964_);
                                            let _e5966_ = (_e5953_ != _e5953_);
                                            if _e5966_ {
                                                phi_26644_ = true;
                                            } else {
                                                phi_26644_ = (0f >= _e5953_);
                                            }
                                            let _e5969_ = phi_26644_;
                                            let _e5970_ = select(_e5953_, 0f, _e5969_);
                                            let _e5971_ = (_e5955_ != _e5955_);
                                            if _e5971_ {
                                                phi_26659_ = true;
                                            } else {
                                                phi_26659_ = (0f >= _e5955_);
                                            }
                                            let _e5974_ = phi_26659_;
                                            let _e5975_ = select(_e5955_, 0f, _e5974_);
                                            if (_e5960_ != _e5960_) {
                                                phi_26674_ = true;
                                            } else {
                                                phi_26674_ = (2.5f <= _e5960_);
                                            }
                                            let _e5979_ = phi_26674_;
                                            let _e5980_ = select(_e5960_, 2.5f, _e5979_);
                                            if (_e5965_ != _e5965_) {
                                                phi_26689_ = true;
                                            } else {
                                                phi_26689_ = (2.5f <= _e5965_);
                                            }
                                            let _e5984_ = phi_26689_;
                                            let _e5985_ = select(_e5965_, 2.5f, _e5984_);
                                            if (_e5970_ != _e5970_) {
                                                phi_26704_ = true;
                                            } else {
                                                phi_26704_ = (2.5f <= _e5970_);
                                            }
                                            let _e5989_ = phi_26704_;
                                            let _e5990_ = select(_e5970_, 2.5f, _e5989_);
                                            if (_e5975_ != _e5975_) {
                                                phi_26719_ = true;
                                            } else {
                                                phi_26719_ = (2.5f <= _e5975_);
                                            }
                                            let _e5994_ = phi_26719_;
                                            let _e5995_ = select(_e5975_, 2.5f, _e5994_);
                                            let _e6009_ = select(0f, _e465_.x, (bitcast<f32>((bitcast<u32>(_e465_.x) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e6011_ = select(0f, _e465_.y, (bitcast<f32>((bitcast<u32>(_e465_.y) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e6013_ = select(0f, _e465_.z, (bitcast<f32>((bitcast<u32>(_e465_.z) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e6015_ = select(0f, _e465_.w, (bitcast<f32>((bitcast<u32>(_e465_.w) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e6016_ = (_e6009_ != _e6009_);
                                            if _e6016_ {
                                                phi_26734_ = true;
                                            } else {
                                                phi_26734_ = (0f >= _e6009_);
                                            }
                                            let _e6019_ = phi_26734_;
                                            let _e6020_ = select(_e6009_, 0f, _e6019_);
                                            let _e6021_ = (_e6011_ != _e6011_);
                                            if _e6021_ {
                                                phi_26749_ = true;
                                            } else {
                                                phi_26749_ = (0f >= _e6011_);
                                            }
                                            let _e6024_ = phi_26749_;
                                            let _e6025_ = select(_e6011_, 0f, _e6024_);
                                            let _e6026_ = (_e6013_ != _e6013_);
                                            if _e6026_ {
                                                phi_26764_ = true;
                                            } else {
                                                phi_26764_ = (0f >= _e6013_);
                                            }
                                            let _e6029_ = phi_26764_;
                                            let _e6030_ = select(_e6013_, 0f, _e6029_);
                                            let _e6031_ = (_e6015_ != _e6015_);
                                            if _e6031_ {
                                                phi_26779_ = true;
                                            } else {
                                                phi_26779_ = (0f >= _e6015_);
                                            }
                                            let _e6034_ = phi_26779_;
                                            let _e6035_ = select(_e6015_, 0f, _e6034_);
                                            if (_e6020_ != _e6020_) {
                                                phi_26794_ = true;
                                            } else {
                                                phi_26794_ = (2.5f <= _e6020_);
                                            }
                                            let _e6039_ = phi_26794_;
                                            let _e6040_ = select(_e6020_, 2.5f, _e6039_);
                                            if (_e6025_ != _e6025_) {
                                                phi_26809_ = true;
                                            } else {
                                                phi_26809_ = (2.5f <= _e6025_);
                                            }
                                            let _e6044_ = phi_26809_;
                                            let _e6045_ = select(_e6025_, 2.5f, _e6044_);
                                            if (_e6030_ != _e6030_) {
                                                phi_26824_ = true;
                                            } else {
                                                phi_26824_ = (2.5f <= _e6030_);
                                            }
                                            let _e6049_ = phi_26824_;
                                            let _e6050_ = select(_e6030_, 2.5f, _e6049_);
                                            if (_e6035_ != _e6035_) {
                                                phi_26839_ = true;
                                            } else {
                                                phi_26839_ = (2.5f <= _e6035_);
                                            }
                                            let _e6054_ = phi_26839_;
                                            let _e6055_ = select(_e6035_, 2.5f, _e6054_);
                                            let _e6069_ = select(0f, _e472_.x, (bitcast<f32>((bitcast<u32>(_e472_.x) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e6071_ = select(0f, _e472_.y, (bitcast<f32>((bitcast<u32>(_e472_.y) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e6073_ = select(0f, _e472_.z, (bitcast<f32>((bitcast<u32>(_e472_.z) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e6075_ = select(0f, _e472_.w, (bitcast<f32>((bitcast<u32>(_e472_.w) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e6076_ = (_e6069_ != _e6069_);
                                            if _e6076_ {
                                                phi_26854_ = true;
                                            } else {
                                                phi_26854_ = (0f >= _e6069_);
                                            }
                                            let _e6079_ = phi_26854_;
                                            let _e6080_ = select(_e6069_, 0f, _e6079_);
                                            let _e6081_ = (_e6071_ != _e6071_);
                                            if _e6081_ {
                                                phi_26869_ = true;
                                            } else {
                                                phi_26869_ = (0f >= _e6071_);
                                            }
                                            let _e6084_ = phi_26869_;
                                            let _e6085_ = select(_e6071_, 0f, _e6084_);
                                            let _e6086_ = (_e6073_ != _e6073_);
                                            if _e6086_ {
                                                phi_26884_ = true;
                                            } else {
                                                phi_26884_ = (0f >= _e6073_);
                                            }
                                            let _e6089_ = phi_26884_;
                                            let _e6090_ = select(_e6073_, 0f, _e6089_);
                                            let _e6091_ = (_e6075_ != _e6075_);
                                            if _e6091_ {
                                                phi_26899_ = true;
                                            } else {
                                                phi_26899_ = (0f >= _e6075_);
                                            }
                                            let _e6094_ = phi_26899_;
                                            let _e6095_ = select(_e6075_, 0f, _e6094_);
                                            if (_e6080_ != _e6080_) {
                                                phi_26914_ = true;
                                            } else {
                                                phi_26914_ = (1000000000000f <= _e6080_);
                                            }
                                            let _e6099_ = phi_26914_;
                                            if (_e6085_ != _e6085_) {
                                                phi_26929_ = true;
                                            } else {
                                                phi_26929_ = (1000000000000f <= _e6085_);
                                            }
                                            let _e6104_ = phi_26929_;
                                            if (_e6090_ != _e6090_) {
                                                phi_26944_ = true;
                                            } else {
                                                phi_26944_ = (1000000000000f <= _e6090_);
                                            }
                                            let _e6109_ = phi_26944_;
                                            if (_e6095_ != _e6095_) {
                                                phi_26959_ = true;
                                            } else {
                                                phi_26959_ = (1000000000000f <= _e6095_);
                                            }
                                            let _e6114_ = phi_26959_;
                                            let _e6116_ = bitcast<u32>(_e5913_);
                                            let _e6117_ = (_e6116_ & 2139095040u);
                                            if (_e6117_ == 2139095040u) {
                                                phi_17875_ = true;
                                            } else {
                                                phi_17875_ = (_e6117_ == 0u);
                                            }
                                            let _e6121_ = phi_17875_;
                                            let _e6124_ = bitcast<u32>(_e5915_);
                                            let _e6125_ = (_e6124_ & 2139095040u);
                                            if (_e6125_ == 2139095040u) {
                                                phi_17892_ = true;
                                            } else {
                                                phi_17892_ = (_e6125_ == 0u);
                                            }
                                            let _e6129_ = phi_17892_;
                                            let _e6132_ = bitcast<u32>(_e5917_);
                                            let _e6133_ = (_e6132_ & 2139095040u);
                                            if (_e6133_ == 2139095040u) {
                                                phi_17909_ = true;
                                            } else {
                                                phi_17909_ = (_e6133_ == 0u);
                                            }
                                            let _e6137_ = phi_17909_;
                                            let _e6140_ = bitcast<u32>(_e5919_);
                                            let _e6141_ = (_e6140_ & 2139095040u);
                                            if (_e6141_ == 2139095040u) {
                                                phi_17926_ = true;
                                            } else {
                                                phi_17926_ = (_e6141_ == 0u);
                                            }
                                            let _e6145_ = phi_17926_;
                                            let _e6150_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e6116_, 0u, _e6121_))) & 2147483647u));
                                            let _e6153_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e6124_, 0u, _e6129_))) & 2147483647u));
                                            let _e6156_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e6132_, 0u, _e6137_))) & 2147483647u));
                                            let _e6159_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e6140_, 0u, _e6145_))) & 2147483647u));
                                            if (_e6150_ != _e6150_) {
                                                phi_26974_ = true;
                                            } else {
                                                phi_26974_ = (1000f <= _e6150_);
                                            }
                                            let _e6163_ = phi_26974_;
                                            let _e6164_ = select(_e6150_, 1000f, _e6163_);
                                            if (_e6153_ != _e6153_) {
                                                phi_26989_ = true;
                                            } else {
                                                phi_26989_ = (1000f <= _e6153_);
                                            }
                                            let _e6168_ = phi_26989_;
                                            let _e6169_ = select(_e6153_, 1000f, _e6168_);
                                            if (_e6156_ != _e6156_) {
                                                phi_27004_ = true;
                                            } else {
                                                phi_27004_ = (1000f <= _e6156_);
                                            }
                                            let _e6173_ = phi_27004_;
                                            let _e6174_ = select(_e6156_, 1000f, _e6173_);
                                            if (_e6159_ != _e6159_) {
                                                phi_27019_ = true;
                                            } else {
                                                phi_27019_ = (1000f <= _e6159_);
                                            }
                                            let _e6178_ = phi_27019_;
                                            let _e6179_ = select(_e6159_, 1000f, _e6178_);
                                            let _e6180_ = (_e6164_ * _e6164_);
                                            let _e6181_ = (_e6169_ * _e6169_);
                                            let _e6182_ = (_e6174_ * _e6174_);
                                            let _e6183_ = (_e6179_ * _e6179_);
                                            if (_e6180_ != _e6180_) {
                                                phi_27034_ = true;
                                            } else {
                                                phi_27034_ = (1000000f <= _e6180_);
                                            }
                                            let _e6187_ = phi_27034_;
                                            if (_e6181_ != _e6181_) {
                                                phi_27049_ = true;
                                            } else {
                                                phi_27049_ = (1000000f <= _e6181_);
                                            }
                                            let _e6192_ = phi_27049_;
                                            if (_e6182_ != _e6182_) {
                                                phi_27064_ = true;
                                            } else {
                                                phi_27064_ = (1000000f <= _e6182_);
                                            }
                                            let _e6197_ = phi_27064_;
                                            if (_e6183_ != _e6183_) {
                                                phi_27079_ = true;
                                            } else {
                                                phi_27079_ = (1000000f <= _e6183_);
                                            }
                                            let _e6202_ = phi_27079_;
                                            let _e6204_ = (select(_e6080_, 1000000000000f, _e6099_) * select(_e6180_, 1000000f, _e6187_));
                                            let _e6205_ = (select(_e6085_, 1000000000000f, _e6104_) * select(_e6181_, 1000000f, _e6192_));
                                            let _e6206_ = (select(_e6090_, 1000000000000f, _e6109_) * select(_e6182_, 1000000f, _e6197_));
                                            let _e6207_ = (select(_e6095_, 1000000000000f, _e6114_) * select(_e6183_, 1000000f, _e6202_));
                                            if (_e6204_ != _e6204_) {
                                                phi_27094_ = true;
                                            } else {
                                                phi_27094_ = (1000000000000f <= _e6204_);
                                            }
                                            let _e6211_ = phi_27094_;
                                            let _e6212_ = select(_e6204_, 1000000000000f, _e6211_);
                                            if (_e6205_ != _e6205_) {
                                                phi_27109_ = true;
                                            } else {
                                                phi_27109_ = (1000000000000f <= _e6205_);
                                            }
                                            let _e6216_ = phi_27109_;
                                            let _e6217_ = select(_e6205_, 1000000000000f, _e6216_);
                                            if (_e6206_ != _e6206_) {
                                                phi_27124_ = true;
                                            } else {
                                                phi_27124_ = (1000000000000f <= _e6206_);
                                            }
                                            let _e6221_ = phi_27124_;
                                            let _e6222_ = select(_e6206_, 1000000000000f, _e6221_);
                                            if (_e6207_ != _e6207_) {
                                                phi_27139_ = true;
                                            } else {
                                                phi_27139_ = (1000000000000f <= _e6207_);
                                            }
                                            let _e6226_ = phi_27139_;
                                            let _e6227_ = select(_e6207_, 1000000000000f, _e6226_);
                                            let _e6228_ = (_e5980_ != _e5980_);
                                            if _e6228_ {
                                                phi_27154_ = true;
                                            } else {
                                                phi_27154_ = (_e6040_ <= _e5980_);
                                            }
                                            let _e6231_ = phi_27154_;
                                            let _e6232_ = select(_e5980_, _e6040_, _e6231_);
                                            let _e6233_ = (_e5985_ != _e5985_);
                                            if _e6233_ {
                                                phi_27169_ = true;
                                            } else {
                                                phi_27169_ = (_e6045_ <= _e5985_);
                                            }
                                            let _e6236_ = phi_27169_;
                                            let _e6237_ = select(_e5985_, _e6045_, _e6236_);
                                            let _e6238_ = (_e5990_ != _e5990_);
                                            if _e6238_ {
                                                phi_27184_ = true;
                                            } else {
                                                phi_27184_ = (_e6050_ <= _e5990_);
                                            }
                                            let _e6241_ = phi_27184_;
                                            let _e6242_ = select(_e5990_, _e6050_, _e6241_);
                                            let _e6243_ = (_e5995_ != _e5995_);
                                            if _e6243_ {
                                                phi_27199_ = true;
                                            } else {
                                                phi_27199_ = (_e6055_ <= _e5995_);
                                            }
                                            let _e6246_ = phi_27199_;
                                            let _e6247_ = select(_e5995_, _e6055_, _e6246_);
                                            if _e6228_ {
                                                phi_27214_ = true;
                                            } else {
                                                phi_27214_ = (_e6040_ >= _e5980_);
                                            }
                                            let _e6250_ = phi_27214_;
                                            let _e6251_ = select(_e5980_, _e6040_, _e6250_);
                                            if _e6233_ {
                                                phi_27229_ = true;
                                            } else {
                                                phi_27229_ = (_e6045_ >= _e5985_);
                                            }
                                            let _e6254_ = phi_27229_;
                                            let _e6255_ = select(_e5985_, _e6045_, _e6254_);
                                            if _e6238_ {
                                                phi_27244_ = true;
                                            } else {
                                                phi_27244_ = (_e6050_ >= _e5990_);
                                            }
                                            let _e6258_ = phi_27244_;
                                            let _e6259_ = select(_e5990_, _e6050_, _e6258_);
                                            if _e6243_ {
                                                phi_27259_ = true;
                                            } else {
                                                phi_27259_ = (_e6055_ >= _e5995_);
                                            }
                                            let _e6262_ = phi_27259_;
                                            let _e6263_ = select(_e5995_, _e6055_, _e6262_);
                                            let _e6272_ = (1f + _e6212_);
                                            let _e6273_ = (1f + _e6217_);
                                            let _e6274_ = (1f + _e6222_);
                                            let _e6275_ = (1f + _e6227_);
                                            let _e6278_ = bitcast<f32>((2129859011u - bitcast<u32>(_e6272_)));
                                            let _e6281_ = bitcast<f32>((2129859011u - bitcast<u32>(_e6273_)));
                                            let _e6284_ = bitcast<f32>((2129859011u - bitcast<u32>(_e6274_)));
                                            let _e6287_ = bitcast<f32>((2129859011u - bitcast<u32>(_e6275_)));
                                            let _e6297_ = (_e6278_ + (_e6278_ * (1f - (_e6272_ * _e6278_))));
                                            let _e6299_ = (_e6281_ + (_e6281_ * (1f - (_e6273_ * _e6281_))));
                                            let _e6301_ = (_e6284_ + (_e6284_ * (1f - (_e6274_ * _e6284_))));
                                            let _e6303_ = (_e6287_ + (_e6287_ * (1f - (_e6275_ * _e6287_))));
                                            let _e6320_ = ((_e5980_ + (_e6040_ * _e6212_)) * (_e6297_ + (_e6297_ * (1f - (_e6272_ * _e6297_)))));
                                            let _e6321_ = ((_e5985_ + (_e6045_ * _e6217_)) * (_e6299_ + (_e6299_ * (1f - (_e6273_ * _e6299_)))));
                                            let _e6322_ = ((_e5990_ + (_e6050_ * _e6222_)) * (_e6301_ + (_e6301_ * (1f - (_e6274_ * _e6301_)))));
                                            let _e6323_ = ((_e5995_ + (_e6055_ * _e6227_)) * (_e6303_ + (_e6303_ * (1f - (_e6275_ * _e6303_)))));
                                            if (_e6320_ != _e6320_) {
                                                phi_27274_ = true;
                                            } else {
                                                phi_27274_ = (_e6232_ >= _e6320_);
                                            }
                                            let _e6327_ = phi_27274_;
                                            let _e6328_ = select(_e6320_, _e6232_, _e6327_);
                                            if (_e6321_ != _e6321_) {
                                                phi_27289_ = true;
                                            } else {
                                                phi_27289_ = (_e6237_ >= _e6321_);
                                            }
                                            let _e6332_ = phi_27289_;
                                            let _e6333_ = select(_e6321_, _e6237_, _e6332_);
                                            if (_e6322_ != _e6322_) {
                                                phi_27304_ = true;
                                            } else {
                                                phi_27304_ = (_e6242_ >= _e6322_);
                                            }
                                            let _e6337_ = phi_27304_;
                                            let _e6338_ = select(_e6322_, _e6242_, _e6337_);
                                            if (_e6323_ != _e6323_) {
                                                phi_27319_ = true;
                                            } else {
                                                phi_27319_ = (_e6247_ >= _e6323_);
                                            }
                                            let _e6342_ = phi_27319_;
                                            let _e6343_ = select(_e6323_, _e6247_, _e6342_);
                                            if (_e6328_ != _e6328_) {
                                                phi_27334_ = true;
                                            } else {
                                                phi_27334_ = (_e6251_ <= _e6328_);
                                            }
                                            let _e6347_ = phi_27334_;
                                            if (_e6333_ != _e6333_) {
                                                phi_27349_ = true;
                                            } else {
                                                phi_27349_ = (_e6255_ <= _e6333_);
                                            }
                                            let _e6352_ = phi_27349_;
                                            if (_e6338_ != _e6338_) {
                                                phi_27364_ = true;
                                            } else {
                                                phi_27364_ = (_e6259_ <= _e6338_);
                                            }
                                            let _e6357_ = phi_27364_;
                                            if (_e6343_ != _e6343_) {
                                                phi_27379_ = true;
                                            } else {
                                                phi_27379_ = (_e6263_ <= _e6343_);
                                            }
                                            let _e6362_ = phi_27379_;
                                            let _e6365_ = select(select(_e6328_, _e6251_, _e6347_), _e5980_, (_e6212_ <= 0f));
                                            let _e6367_ = select(select(_e6333_, _e6255_, _e6352_), _e5985_, (_e6217_ <= 0f));
                                            let _e6369_ = select(select(_e6338_, _e6259_, _e6357_), _e5990_, (_e6222_ <= 0f));
                                            let _e6371_ = select(select(_e6343_, _e6263_, _e6362_), _e5995_, (_e6227_ <= 0f));
                                            if _e5956_ {
                                                phi_27394_ = true;
                                            } else {
                                                phi_27394_ = (0f >= _e5949_);
                                            }
                                            let _e6376_ = phi_27394_;
                                            let _e6377_ = select(_e5949_, 0f, _e6376_);
                                            if _e5961_ {
                                                phi_27409_ = true;
                                            } else {
                                                phi_27409_ = (0f >= _e5951_);
                                            }
                                            let _e6380_ = phi_27409_;
                                            let _e6381_ = select(_e5951_, 0f, _e6380_);
                                            if _e5966_ {
                                                phi_27424_ = true;
                                            } else {
                                                phi_27424_ = (0f >= _e5953_);
                                            }
                                            let _e6384_ = phi_27424_;
                                            let _e6385_ = select(_e5953_, 0f, _e6384_);
                                            if _e5971_ {
                                                phi_27439_ = true;
                                            } else {
                                                phi_27439_ = (0f >= _e5955_);
                                            }
                                            let _e6388_ = phi_27439_;
                                            let _e6389_ = select(_e5955_, 0f, _e6388_);
                                            if (_e6377_ != _e6377_) {
                                                phi_27454_ = true;
                                            } else {
                                                phi_27454_ = (2.5f <= _e6377_);
                                            }
                                            let _e6393_ = phi_27454_;
                                            let _e6394_ = select(_e6377_, 2.5f, _e6393_);
                                            if (_e6381_ != _e6381_) {
                                                phi_27469_ = true;
                                            } else {
                                                phi_27469_ = (2.5f <= _e6381_);
                                            }
                                            let _e6398_ = phi_27469_;
                                            let _e6399_ = select(_e6381_, 2.5f, _e6398_);
                                            if (_e6385_ != _e6385_) {
                                                phi_27484_ = true;
                                            } else {
                                                phi_27484_ = (2.5f <= _e6385_);
                                            }
                                            let _e6403_ = phi_27484_;
                                            let _e6404_ = select(_e6385_, 2.5f, _e6403_);
                                            if (_e6389_ != _e6389_) {
                                                phi_27499_ = true;
                                            } else {
                                                phi_27499_ = (2.5f <= _e6389_);
                                            }
                                            let _e6408_ = phi_27499_;
                                            let _e6409_ = select(_e6389_, 2.5f, _e6408_);
                                            if _e6016_ {
                                                phi_27514_ = true;
                                            } else {
                                                phi_27514_ = (0f >= _e6009_);
                                            }
                                            let _e6412_ = phi_27514_;
                                            let _e6413_ = select(_e6009_, 0f, _e6412_);
                                            if _e6021_ {
                                                phi_27529_ = true;
                                            } else {
                                                phi_27529_ = (0f >= _e6011_);
                                            }
                                            let _e6416_ = phi_27529_;
                                            let _e6417_ = select(_e6011_, 0f, _e6416_);
                                            if _e6026_ {
                                                phi_27544_ = true;
                                            } else {
                                                phi_27544_ = (0f >= _e6013_);
                                            }
                                            let _e6420_ = phi_27544_;
                                            let _e6421_ = select(_e6013_, 0f, _e6420_);
                                            if _e6031_ {
                                                phi_27559_ = true;
                                            } else {
                                                phi_27559_ = (0f >= _e6015_);
                                            }
                                            let _e6424_ = phi_27559_;
                                            let _e6425_ = select(_e6015_, 0f, _e6424_);
                                            if (_e6413_ != _e6413_) {
                                                phi_27574_ = true;
                                            } else {
                                                phi_27574_ = (2.5f <= _e6413_);
                                            }
                                            let _e6429_ = phi_27574_;
                                            let _e6430_ = select(_e6413_, 2.5f, _e6429_);
                                            if (_e6417_ != _e6417_) {
                                                phi_27589_ = true;
                                            } else {
                                                phi_27589_ = (2.5f <= _e6417_);
                                            }
                                            let _e6434_ = phi_27589_;
                                            let _e6435_ = select(_e6417_, 2.5f, _e6434_);
                                            if (_e6421_ != _e6421_) {
                                                phi_27604_ = true;
                                            } else {
                                                phi_27604_ = (2.5f <= _e6421_);
                                            }
                                            let _e6439_ = phi_27604_;
                                            let _e6440_ = select(_e6421_, 2.5f, _e6439_);
                                            if (_e6425_ != _e6425_) {
                                                phi_27619_ = true;
                                            } else {
                                                phi_27619_ = (2.5f <= _e6425_);
                                            }
                                            let _e6444_ = phi_27619_;
                                            let _e6445_ = select(_e6425_, 2.5f, _e6444_);
                                            if _e6076_ {
                                                phi_27634_ = true;
                                            } else {
                                                phi_27634_ = (0f >= _e6069_);
                                            }
                                            let _e6448_ = phi_27634_;
                                            let _e6449_ = select(_e6069_, 0f, _e6448_);
                                            if _e6081_ {
                                                phi_27649_ = true;
                                            } else {
                                                phi_27649_ = (0f >= _e6071_);
                                            }
                                            let _e6452_ = phi_27649_;
                                            let _e6453_ = select(_e6071_, 0f, _e6452_);
                                            if _e6086_ {
                                                phi_27664_ = true;
                                            } else {
                                                phi_27664_ = (0f >= _e6073_);
                                            }
                                            let _e6456_ = phi_27664_;
                                            let _e6457_ = select(_e6073_, 0f, _e6456_);
                                            if _e6091_ {
                                                phi_27679_ = true;
                                            } else {
                                                phi_27679_ = (0f >= _e6075_);
                                            }
                                            let _e6460_ = phi_27679_;
                                            let _e6461_ = select(_e6075_, 0f, _e6460_);
                                            if (_e6449_ != _e6449_) {
                                                phi_27694_ = true;
                                            } else {
                                                phi_27694_ = (1000000000000f <= _e6449_);
                                            }
                                            let _e6465_ = phi_27694_;
                                            if (_e6453_ != _e6453_) {
                                                phi_27709_ = true;
                                            } else {
                                                phi_27709_ = (1000000000000f <= _e6453_);
                                            }
                                            let _e6470_ = phi_27709_;
                                            if (_e6457_ != _e6457_) {
                                                phi_27724_ = true;
                                            } else {
                                                phi_27724_ = (1000000000000f <= _e6457_);
                                            }
                                            let _e6475_ = phi_27724_;
                                            if (_e6461_ != _e6461_) {
                                                phi_27739_ = true;
                                            } else {
                                                phi_27739_ = (1000000000000f <= _e6461_);
                                            }
                                            let _e6480_ = phi_27739_;
                                            let _e6482_ = bitcast<u32>(_e5926_);
                                            let _e6483_ = (_e6482_ & 2139095040u);
                                            if (_e6483_ == 2139095040u) {
                                                phi_18210_ = true;
                                            } else {
                                                phi_18210_ = (_e6483_ == 0u);
                                            }
                                            let _e6487_ = phi_18210_;
                                            let _e6490_ = bitcast<u32>(_e5928_);
                                            let _e6491_ = (_e6490_ & 2139095040u);
                                            if (_e6491_ == 2139095040u) {
                                                phi_18227_ = true;
                                            } else {
                                                phi_18227_ = (_e6491_ == 0u);
                                            }
                                            let _e6495_ = phi_18227_;
                                            let _e6498_ = bitcast<u32>(_e5930_);
                                            let _e6499_ = (_e6498_ & 2139095040u);
                                            if (_e6499_ == 2139095040u) {
                                                phi_18244_ = true;
                                            } else {
                                                phi_18244_ = (_e6499_ == 0u);
                                            }
                                            let _e6503_ = phi_18244_;
                                            let _e6506_ = bitcast<u32>(_e5932_);
                                            let _e6507_ = (_e6506_ & 2139095040u);
                                            if (_e6507_ == 2139095040u) {
                                                phi_18261_ = true;
                                            } else {
                                                phi_18261_ = (_e6507_ == 0u);
                                            }
                                            let _e6511_ = phi_18261_;
                                            let _e6516_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e6482_, 0u, _e6487_))) & 2147483647u));
                                            let _e6519_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e6490_, 0u, _e6495_))) & 2147483647u));
                                            let _e6522_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e6498_, 0u, _e6503_))) & 2147483647u));
                                            let _e6525_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e6506_, 0u, _e6511_))) & 2147483647u));
                                            if (_e6516_ != _e6516_) {
                                                phi_27754_ = true;
                                            } else {
                                                phi_27754_ = (1000f <= _e6516_);
                                            }
                                            let _e6529_ = phi_27754_;
                                            let _e6530_ = select(_e6516_, 1000f, _e6529_);
                                            if (_e6519_ != _e6519_) {
                                                phi_27769_ = true;
                                            } else {
                                                phi_27769_ = (1000f <= _e6519_);
                                            }
                                            let _e6534_ = phi_27769_;
                                            let _e6535_ = select(_e6519_, 1000f, _e6534_);
                                            if (_e6522_ != _e6522_) {
                                                phi_27784_ = true;
                                            } else {
                                                phi_27784_ = (1000f <= _e6522_);
                                            }
                                            let _e6539_ = phi_27784_;
                                            let _e6540_ = select(_e6522_, 1000f, _e6539_);
                                            if (_e6525_ != _e6525_) {
                                                phi_27799_ = true;
                                            } else {
                                                phi_27799_ = (1000f <= _e6525_);
                                            }
                                            let _e6544_ = phi_27799_;
                                            let _e6545_ = select(_e6525_, 1000f, _e6544_);
                                            let _e6546_ = (_e6530_ * _e6530_);
                                            let _e6547_ = (_e6535_ * _e6535_);
                                            let _e6548_ = (_e6540_ * _e6540_);
                                            let _e6549_ = (_e6545_ * _e6545_);
                                            if (_e6546_ != _e6546_) {
                                                phi_27814_ = true;
                                            } else {
                                                phi_27814_ = (1000000f <= _e6546_);
                                            }
                                            let _e6553_ = phi_27814_;
                                            if (_e6547_ != _e6547_) {
                                                phi_27829_ = true;
                                            } else {
                                                phi_27829_ = (1000000f <= _e6547_);
                                            }
                                            let _e6558_ = phi_27829_;
                                            if (_e6548_ != _e6548_) {
                                                phi_27844_ = true;
                                            } else {
                                                phi_27844_ = (1000000f <= _e6548_);
                                            }
                                            let _e6563_ = phi_27844_;
                                            if (_e6549_ != _e6549_) {
                                                phi_27859_ = true;
                                            } else {
                                                phi_27859_ = (1000000f <= _e6549_);
                                            }
                                            let _e6568_ = phi_27859_;
                                            let _e6570_ = (select(_e6449_, 1000000000000f, _e6465_) * select(_e6546_, 1000000f, _e6553_));
                                            let _e6571_ = (select(_e6453_, 1000000000000f, _e6470_) * select(_e6547_, 1000000f, _e6558_));
                                            let _e6572_ = (select(_e6457_, 1000000000000f, _e6475_) * select(_e6548_, 1000000f, _e6563_));
                                            let _e6573_ = (select(_e6461_, 1000000000000f, _e6480_) * select(_e6549_, 1000000f, _e6568_));
                                            if (_e6570_ != _e6570_) {
                                                phi_27874_ = true;
                                            } else {
                                                phi_27874_ = (1000000000000f <= _e6570_);
                                            }
                                            let _e6577_ = phi_27874_;
                                            let _e6578_ = select(_e6570_, 1000000000000f, _e6577_);
                                            if (_e6571_ != _e6571_) {
                                                phi_27889_ = true;
                                            } else {
                                                phi_27889_ = (1000000000000f <= _e6571_);
                                            }
                                            let _e6582_ = phi_27889_;
                                            let _e6583_ = select(_e6571_, 1000000000000f, _e6582_);
                                            if (_e6572_ != _e6572_) {
                                                phi_27904_ = true;
                                            } else {
                                                phi_27904_ = (1000000000000f <= _e6572_);
                                            }
                                            let _e6587_ = phi_27904_;
                                            let _e6588_ = select(_e6572_, 1000000000000f, _e6587_);
                                            if (_e6573_ != _e6573_) {
                                                phi_27919_ = true;
                                            } else {
                                                phi_27919_ = (1000000000000f <= _e6573_);
                                            }
                                            let _e6592_ = phi_27919_;
                                            let _e6593_ = select(_e6573_, 1000000000000f, _e6592_);
                                            let _e6594_ = (_e6394_ != _e6394_);
                                            if _e6594_ {
                                                phi_27934_ = true;
                                            } else {
                                                phi_27934_ = (_e6430_ <= _e6394_);
                                            }
                                            let _e6597_ = phi_27934_;
                                            let _e6598_ = select(_e6394_, _e6430_, _e6597_);
                                            let _e6599_ = (_e6399_ != _e6399_);
                                            if _e6599_ {
                                                phi_27949_ = true;
                                            } else {
                                                phi_27949_ = (_e6435_ <= _e6399_);
                                            }
                                            let _e6602_ = phi_27949_;
                                            let _e6603_ = select(_e6399_, _e6435_, _e6602_);
                                            let _e6604_ = (_e6404_ != _e6404_);
                                            if _e6604_ {
                                                phi_27964_ = true;
                                            } else {
                                                phi_27964_ = (_e6440_ <= _e6404_);
                                            }
                                            let _e6607_ = phi_27964_;
                                            let _e6608_ = select(_e6404_, _e6440_, _e6607_);
                                            let _e6609_ = (_e6409_ != _e6409_);
                                            if _e6609_ {
                                                phi_27979_ = true;
                                            } else {
                                                phi_27979_ = (_e6445_ <= _e6409_);
                                            }
                                            let _e6612_ = phi_27979_;
                                            let _e6613_ = select(_e6409_, _e6445_, _e6612_);
                                            if _e6594_ {
                                                phi_27994_ = true;
                                            } else {
                                                phi_27994_ = (_e6430_ >= _e6394_);
                                            }
                                            let _e6616_ = phi_27994_;
                                            let _e6617_ = select(_e6394_, _e6430_, _e6616_);
                                            if _e6599_ {
                                                phi_28009_ = true;
                                            } else {
                                                phi_28009_ = (_e6435_ >= _e6399_);
                                            }
                                            let _e6620_ = phi_28009_;
                                            let _e6621_ = select(_e6399_, _e6435_, _e6620_);
                                            if _e6604_ {
                                                phi_28024_ = true;
                                            } else {
                                                phi_28024_ = (_e6440_ >= _e6404_);
                                            }
                                            let _e6624_ = phi_28024_;
                                            let _e6625_ = select(_e6404_, _e6440_, _e6624_);
                                            if _e6609_ {
                                                phi_28039_ = true;
                                            } else {
                                                phi_28039_ = (_e6445_ >= _e6409_);
                                            }
                                            let _e6628_ = phi_28039_;
                                            let _e6629_ = select(_e6409_, _e6445_, _e6628_);
                                            let _e6638_ = (1f + _e6578_);
                                            let _e6639_ = (1f + _e6583_);
                                            let _e6640_ = (1f + _e6588_);
                                            let _e6641_ = (1f + _e6593_);
                                            let _e6644_ = bitcast<f32>((2129859011u - bitcast<u32>(_e6638_)));
                                            let _e6647_ = bitcast<f32>((2129859011u - bitcast<u32>(_e6639_)));
                                            let _e6650_ = bitcast<f32>((2129859011u - bitcast<u32>(_e6640_)));
                                            let _e6653_ = bitcast<f32>((2129859011u - bitcast<u32>(_e6641_)));
                                            let _e6663_ = (_e6644_ + (_e6644_ * (1f - (_e6638_ * _e6644_))));
                                            let _e6665_ = (_e6647_ + (_e6647_ * (1f - (_e6639_ * _e6647_))));
                                            let _e6667_ = (_e6650_ + (_e6650_ * (1f - (_e6640_ * _e6650_))));
                                            let _e6669_ = (_e6653_ + (_e6653_ * (1f - (_e6641_ * _e6653_))));
                                            let _e6686_ = ((_e6394_ + (_e6430_ * _e6578_)) * (_e6663_ + (_e6663_ * (1f - (_e6638_ * _e6663_)))));
                                            let _e6687_ = ((_e6399_ + (_e6435_ * _e6583_)) * (_e6665_ + (_e6665_ * (1f - (_e6639_ * _e6665_)))));
                                            let _e6688_ = ((_e6404_ + (_e6440_ * _e6588_)) * (_e6667_ + (_e6667_ * (1f - (_e6640_ * _e6667_)))));
                                            let _e6689_ = ((_e6409_ + (_e6445_ * _e6593_)) * (_e6669_ + (_e6669_ * (1f - (_e6641_ * _e6669_)))));
                                            if (_e6686_ != _e6686_) {
                                                phi_28054_ = true;
                                            } else {
                                                phi_28054_ = (_e6598_ >= _e6686_);
                                            }
                                            let _e6693_ = phi_28054_;
                                            let _e6694_ = select(_e6686_, _e6598_, _e6693_);
                                            if (_e6687_ != _e6687_) {
                                                phi_28069_ = true;
                                            } else {
                                                phi_28069_ = (_e6603_ >= _e6687_);
                                            }
                                            let _e6698_ = phi_28069_;
                                            let _e6699_ = select(_e6687_, _e6603_, _e6698_);
                                            if (_e6688_ != _e6688_) {
                                                phi_28084_ = true;
                                            } else {
                                                phi_28084_ = (_e6608_ >= _e6688_);
                                            }
                                            let _e6703_ = phi_28084_;
                                            let _e6704_ = select(_e6688_, _e6608_, _e6703_);
                                            if (_e6689_ != _e6689_) {
                                                phi_28099_ = true;
                                            } else {
                                                phi_28099_ = (_e6613_ >= _e6689_);
                                            }
                                            let _e6708_ = phi_28099_;
                                            let _e6709_ = select(_e6689_, _e6613_, _e6708_);
                                            if (_e6694_ != _e6694_) {
                                                phi_28114_ = true;
                                            } else {
                                                phi_28114_ = (_e6617_ <= _e6694_);
                                            }
                                            let _e6713_ = phi_28114_;
                                            if (_e6699_ != _e6699_) {
                                                phi_28129_ = true;
                                            } else {
                                                phi_28129_ = (_e6621_ <= _e6699_);
                                            }
                                            let _e6718_ = phi_28129_;
                                            if (_e6704_ != _e6704_) {
                                                phi_28144_ = true;
                                            } else {
                                                phi_28144_ = (_e6625_ <= _e6704_);
                                            }
                                            let _e6723_ = phi_28144_;
                                            if (_e6709_ != _e6709_) {
                                                phi_28159_ = true;
                                            } else {
                                                phi_28159_ = (_e6629_ <= _e6709_);
                                            }
                                            let _e6728_ = phi_28159_;
                                            let _e6731_ = select(select(_e6694_, _e6617_, _e6713_), _e6394_, (_e6578_ <= 0f));
                                            let _e6733_ = select(select(_e6699_, _e6621_, _e6718_), _e6399_, (_e6583_ <= 0f));
                                            let _e6735_ = select(select(_e6704_, _e6625_, _e6723_), _e6404_, (_e6588_ <= 0f));
                                            let _e6737_ = select(select(_e6709_, _e6629_, _e6728_), _e6409_, (_e6593_ <= 0f));
                                            let _e6749_ = (((_e6365_ * _e646_) * _e5876_[0]) + (_e718_ * _e5913_));
                                            let _e6751_ = (((_e6367_ * _e664_) * _e5876_[1]) + (_e736_ * _e5915_));
                                            let _e6753_ = (((_e6369_ * _e682_) * _e5876_[2]) + (_e754_ * _e5917_));
                                            let _e6755_ = (((_e6371_ * _e700_) * _e5876_[3]) + (_e772_ * _e5919_));
                                            let _e6769_ = select(0f, _e6749_, (bitcast<f32>((bitcast<u32>(_e6749_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e6771_ = select(0f, _e6751_, (bitcast<f32>((bitcast<u32>(_e6751_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e6773_ = select(0f, _e6753_, (bitcast<f32>((bitcast<u32>(_e6753_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e6775_ = select(0f, _e6755_, (bitcast<f32>((bitcast<u32>(_e6755_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            if (_e6769_ != _e6769_) {
                                                phi_28174_ = true;
                                            } else {
                                                phi_28174_ = (-4096f >= _e6769_);
                                            }
                                            let _e6779_ = phi_28174_;
                                            let _e6780_ = select(_e6769_, -4096f, _e6779_);
                                            if (_e6771_ != _e6771_) {
                                                phi_28189_ = true;
                                            } else {
                                                phi_28189_ = (-4096f >= _e6771_);
                                            }
                                            let _e6784_ = phi_28189_;
                                            let _e6785_ = select(_e6771_, -4096f, _e6784_);
                                            if (_e6773_ != _e6773_) {
                                                phi_28204_ = true;
                                            } else {
                                                phi_28204_ = (-4096f >= _e6773_);
                                            }
                                            let _e6789_ = phi_28204_;
                                            let _e6790_ = select(_e6773_, -4096f, _e6789_);
                                            if (_e6775_ != _e6775_) {
                                                phi_28219_ = true;
                                            } else {
                                                phi_28219_ = (-4096f >= _e6775_);
                                            }
                                            let _e6794_ = phi_28219_;
                                            let _e6795_ = select(_e6775_, -4096f, _e6794_);
                                            if (_e6780_ != _e6780_) {
                                                phi_28234_ = true;
                                            } else {
                                                phi_28234_ = (4096f <= _e6780_);
                                            }
                                            let _e6799_ = phi_28234_;
                                            let _e6800_ = select(_e6780_, 4096f, _e6799_);
                                            if (_e6785_ != _e6785_) {
                                                phi_28249_ = true;
                                            } else {
                                                phi_28249_ = (4096f <= _e6785_);
                                            }
                                            let _e6804_ = phi_28249_;
                                            let _e6805_ = select(_e6785_, 4096f, _e6804_);
                                            if (_e6790_ != _e6790_) {
                                                phi_28264_ = true;
                                            } else {
                                                phi_28264_ = (4096f <= _e6790_);
                                            }
                                            let _e6809_ = phi_28264_;
                                            let _e6810_ = select(_e6790_, 4096f, _e6809_);
                                            if (_e6795_ != _e6795_) {
                                                phi_28279_ = true;
                                            } else {
                                                phi_28279_ = (4096f <= _e6795_);
                                            }
                                            let _e6814_ = phi_28279_;
                                            let _e6815_ = select(_e6795_, 4096f, _e6814_);
                                            let _e6827_ = (((_e6731_ * _e646_) * _e5883_[0]) + (_e718_ * _e5926_));
                                            let _e6829_ = (((_e6733_ * _e664_) * _e5883_[1]) + (_e736_ * _e5928_));
                                            let _e6831_ = (((_e6735_ * _e682_) * _e5883_[2]) + (_e754_ * _e5930_));
                                            let _e6833_ = (((_e6737_ * _e700_) * _e5883_[3]) + (_e772_ * _e5932_));
                                            let _e6847_ = select(0f, _e6827_, (bitcast<f32>((bitcast<u32>(_e6827_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e6849_ = select(0f, _e6829_, (bitcast<f32>((bitcast<u32>(_e6829_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e6851_ = select(0f, _e6831_, (bitcast<f32>((bitcast<u32>(_e6831_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e6853_ = select(0f, _e6833_, (bitcast<f32>((bitcast<u32>(_e6833_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            if (_e6847_ != _e6847_) {
                                                phi_28294_ = true;
                                            } else {
                                                phi_28294_ = (-4096f >= _e6847_);
                                            }
                                            let _e6857_ = phi_28294_;
                                            let _e6858_ = select(_e6847_, -4096f, _e6857_);
                                            if (_e6849_ != _e6849_) {
                                                phi_28309_ = true;
                                            } else {
                                                phi_28309_ = (-4096f >= _e6849_);
                                            }
                                            let _e6862_ = phi_28309_;
                                            let _e6863_ = select(_e6849_, -4096f, _e6862_);
                                            if (_e6851_ != _e6851_) {
                                                phi_28324_ = true;
                                            } else {
                                                phi_28324_ = (-4096f >= _e6851_);
                                            }
                                            let _e6867_ = phi_28324_;
                                            let _e6868_ = select(_e6851_, -4096f, _e6867_);
                                            if (_e6853_ != _e6853_) {
                                                phi_28339_ = true;
                                            } else {
                                                phi_28339_ = (-4096f >= _e6853_);
                                            }
                                            let _e6872_ = phi_28339_;
                                            let _e6873_ = select(_e6853_, -4096f, _e6872_);
                                            if (_e6858_ != _e6858_) {
                                                phi_28354_ = true;
                                            } else {
                                                phi_28354_ = (4096f <= _e6858_);
                                            }
                                            let _e6877_ = phi_28354_;
                                            let _e6878_ = select(_e6858_, 4096f, _e6877_);
                                            if (_e6863_ != _e6863_) {
                                                phi_28369_ = true;
                                            } else {
                                                phi_28369_ = (4096f <= _e6863_);
                                            }
                                            let _e6882_ = phi_28369_;
                                            let _e6883_ = select(_e6863_, 4096f, _e6882_);
                                            if (_e6868_ != _e6868_) {
                                                phi_28384_ = true;
                                            } else {
                                                phi_28384_ = (4096f <= _e6868_);
                                            }
                                            let _e6887_ = phi_28384_;
                                            let _e6888_ = select(_e6868_, 4096f, _e6887_);
                                            if (_e6873_ != _e6873_) {
                                                phi_28399_ = true;
                                            } else {
                                                phi_28399_ = (4096f <= _e6873_);
                                            }
                                            let _e6892_ = phi_28399_;
                                            let _e6893_ = select(_e6873_, 4096f, _e6892_);
                                            local_17_ = array<f32, 4>(_e6800_, _e6805_, _e6810_, _e6815_);
                                            local_18_ = array<f32, 4>(_e6878_, _e6883_, _e6888_, _e6893_);
                                            phi_18559_ = type_15_(0u, 4u);
                                            loop {
                                                let _e6899_ = phi_18559_;
                                                if (_e6899_.member < _e6899_.member_1_) {
                                                    phi_18560_ = type_15_((_e6899_.member + 1u), _e6899_.member_1_);
                                                    phi_18583_ = type_15_(1u, _e6899_.member);
                                                } else {
                                                    phi_18560_ = _e6899_;
                                                    phi_18583_ = type_15_(0u, u32());
                                                }
                                                let _e6912_ = phi_18560_;
                                                let _e6914_ = phi_18583_;
                                                let _e6918_ = (bitcast<i32>(_e6914_.member) != 0i);
                                                if _e6918_ {
                                                    let _e6919_ = (_e6914_.member_1_ < 4u);
                                                    if _e6919_ {
                                                    } else {
                                                        phi_34943_ = true;
                                                        break;
                                                    }
                                                    let _e6921_ = local_17_[_e6914_.member_1_];
                                                    let _e6923_ = ((_e6914_.member_1_ * 128u) + _e197_);
                                                    if (_e6923_ < 1536u) {
                                                    } else {
                                                        phi_34943_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e6923_] = _e6921_;
                                                    if _e6919_ {
                                                    } else {
                                                        phi_34943_ = true;
                                                        break;
                                                    }
                                                    let _e6927_ = local_18_[_e6914_.member_1_];
                                                    let _e6930_ = (((4u + _e6914_.member_1_) * 128u) + _e197_);
                                                    if (_e6930_ < 1536u) {
                                                    } else {
                                                        phi_34943_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e6930_] = _e6927_;
                                                }
                                                phi_18559_ = _e6912_;
                                                phi_34943_ = _e5875_;
                                                if !(_e6918_) {
                                                    break;
                                                }
                                            }
                                            let _e6935_ = phi_34943_;
                                            phi_36224_ = _e6935_;
                                            if _e6935_ {
                                                break;
                                            }
                                            phi_35248_ = _e6935_;
                                            phi_18622_ = type_32_(array<f32, 4>(_e6878_, _e6883_, _e6888_, _e6893_));
                                            phi_18623_ = type_32_(array<f32, 4>(_e6800_, _e6805_, _e6810_, _e6815_));
                                            phi_18624_ = type_32_(array<f32, 4>(_e6731_, _e6733_, _e6735_, _e6737_));
                                            phi_18625_ = type_32_(array<f32, 4>(_e6365_, _e6367_, _e6369_, _e6371_));
                                            phi_18626_ = type_32_(array<f32, 4>(_e5883_[0], _e5883_[1], _e5883_[2], _e5883_[3]));
                                            phi_18627_ = type_32_(array<f32, 4>(_e5876_[0], _e5876_[1], _e5876_[2], _e5876_[3]));
                                            phi_18628_ = type_32_(array<f32, 4>(_e5926_, _e5928_, _e5930_, _e5932_));
                                            phi_18629_ = type_32_(array<f32, 4>(_e5913_, _e5915_, _e5917_, _e5919_));
                                        } else {
                                            phi_35248_ = _e5820_;
                                            phi_18622_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                            phi_18623_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                            phi_18624_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                            phi_18625_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                            phi_18626_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                            phi_18627_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                            phi_18628_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                            phi_18629_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                        }
                                        let _e6937_ = phi_35248_;
                                        let _e6939_ = phi_18622_;
                                        let _e6941_ = phi_18623_;
                                        let _e6943_ = phi_18624_;
                                        let _e6945_ = phi_18625_;
                                        let _e6947_ = phi_18626_;
                                        let _e6949_ = phi_18627_;
                                        let _e6951_ = phi_18628_;
                                        let _e6953_ = phi_18629_;
                                        phi_35247_ = _e6937_;
                                        phi_18630_ = _e6939_;
                                        phi_18631_ = _e6941_;
                                        phi_18632_ = _e6943_;
                                        phi_18633_ = _e6945_;
                                        phi_18634_ = _e6947_;
                                        phi_18635_ = _e6949_;
                                        phi_18636_ = _e6951_;
                                        phi_18637_ = _e6953_;
                                    } else {
                                        phi_35247_ = _e5820_;
                                        phi_18630_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                        phi_18631_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                        phi_18632_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                        phi_18633_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                        phi_18634_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                        phi_18635_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                        phi_18636_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                        phi_18637_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                    }
                                    let _e6955_ = phi_35247_;
                                    let _e6957_ = phi_18630_;
                                    let _e6959_ = phi_18631_;
                                    let _e6961_ = phi_18632_;
                                    let _e6963_ = phi_18633_;
                                    let _e6965_ = phi_18634_;
                                    let _e6967_ = phi_18635_;
                                    let _e6969_ = phi_18636_;
                                    let _e6971_ = phi_18637_;
                                    workgroupBarrier();
                                    if _e5821_ {
                                        if _e2358_ {
                                            local_19_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            local_20_ = array<f32, 4>(0f, 0f, 0f, 0f);
                                            if (_e197_ == 0u) {
                                                phi_18651_ = type_15_(0u, 4u);
                                                loop {
                                                    let _e7013_ = phi_18651_;
                                                    if (_e7013_.member < _e7013_.member_1_) {
                                                        phi_18652_ = type_15_((_e7013_.member + 1u), _e7013_.member_1_);
                                                        phi_18675_ = type_15_(1u, _e7013_.member);
                                                    } else {
                                                        phi_18652_ = _e7013_;
                                                        phi_18675_ = type_15_(0u, u32());
                                                    }
                                                    let _e7026_ = phi_18652_;
                                                    let _e7028_ = phi_18675_;
                                                    let _e7032_ = (bitcast<i32>(_e7028_.member) != 0i);
                                                    if _e7032_ {
                                                        let _e7033_ = (24u + _e7028_.member_1_);
                                                        if (_e7033_ < 256u) {
                                                        } else {
                                                            phi_35249_ = true;
                                                            break;
                                                        }
                                                        let _e7036_ = aux_scratch[_e7033_];
                                                        let _e7037_ = (_e7028_.member_1_ < 4u);
                                                        if _e7037_ {
                                                        } else {
                                                            phi_35249_ = true;
                                                            break;
                                                        }
                                                        local_19_[_e7028_.member_1_] = _e7036_;
                                                        let _e7039_ = (28u + _e7028_.member_1_);
                                                        if (_e7039_ < 256u) {
                                                        } else {
                                                            phi_35249_ = true;
                                                            break;
                                                        }
                                                        let _e7042_ = aux_scratch[_e7039_];
                                                        if _e7037_ {
                                                        } else {
                                                            phi_35249_ = true;
                                                            break;
                                                        }
                                                        local_20_[_e7028_.member_1_] = _e7042_;
                                                    }
                                                    phi_18651_ = _e7026_;
                                                    phi_35249_ = _e6955_;
                                                    if !(_e7032_) {
                                                        break;
                                                    }
                                                }
                                                let _e7046_ = phi_35249_;
                                                phi_36224_ = _e7046_;
                                                if _e7046_ {
                                                    break;
                                                }
                                                phi_36215_ = _e7046_;
                                            } else {
                                                let _e6973_ = (_e197_ - 1u);
                                                phi_18714_ = type_15_(0u, 4u);
                                                loop {
                                                    let _e6975_ = phi_18714_;
                                                    if (_e6975_.member < _e6975_.member_1_) {
                                                        phi_18715_ = type_15_((_e6975_.member + 1u), _e6975_.member_1_);
                                                        phi_18738_ = type_15_(1u, _e6975_.member);
                                                    } else {
                                                        phi_18715_ = _e6975_;
                                                        phi_18738_ = type_15_(0u, u32());
                                                    }
                                                    let _e6988_ = phi_18715_;
                                                    let _e6990_ = phi_18738_;
                                                    let _e6994_ = (bitcast<i32>(_e6990_.member) != 0i);
                                                    if _e6994_ {
                                                        let _e6996_ = ((_e6990_.member_1_ * 128u) + _e6973_);
                                                        if (_e6996_ < 1536u) {
                                                        } else {
                                                            phi_35243_ = true;
                                                            break;
                                                        }
                                                        let _e6999_ = scan_scratch[_e6996_];
                                                        let _e7000_ = (_e6990_.member_1_ < 4u);
                                                        if _e7000_ {
                                                        } else {
                                                            phi_35243_ = true;
                                                            break;
                                                        }
                                                        local_19_[_e6990_.member_1_] = _e6999_;
                                                        let _e7004_ = (((4u + _e6990_.member_1_) * 128u) + _e6973_);
                                                        if (_e7004_ < 1536u) {
                                                        } else {
                                                            phi_35243_ = true;
                                                            break;
                                                        }
                                                        let _e7007_ = scan_scratch[_e7004_];
                                                        if _e7000_ {
                                                        } else {
                                                            phi_35243_ = true;
                                                            break;
                                                        }
                                                        local_20_[_e6990_.member_1_] = _e7007_;
                                                    }
                                                    phi_18714_ = _e6988_;
                                                    phi_35243_ = _e6955_;
                                                    if !(_e6994_) {
                                                        break;
                                                    }
                                                }
                                                let _e7011_ = phi_35243_;
                                                phi_36224_ = _e7011_;
                                                if _e7011_ {
                                                    break;
                                                }
                                                phi_36215_ = _e7011_;
                                            }
                                            let _e7048_ = phi_36215_;
                                            let _e7049_ = local_19_;
                                            let _e7067_ = select(0f, _e862_, (bitcast<f32>((bitcast<u32>(_e862_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e7069_ = select(0f, _e880_, (bitcast<f32>((bitcast<u32>(_e880_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e7071_ = select(0f, _e898_, (bitcast<f32>((bitcast<u32>(_e898_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e7073_ = select(0f, _e916_, (bitcast<f32>((bitcast<u32>(_e916_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e7074_ = (_e7067_ != _e7067_);
                                            if _e7074_ {
                                                phi_28414_ = true;
                                            } else {
                                                phi_28414_ = (0f >= _e7067_);
                                            }
                                            let _e7077_ = phi_28414_;
                                            let _e7078_ = select(_e7067_, 0f, _e7077_);
                                            let _e7079_ = (_e7069_ != _e7069_);
                                            if _e7079_ {
                                                phi_28429_ = true;
                                            } else {
                                                phi_28429_ = (0f >= _e7069_);
                                            }
                                            let _e7082_ = phi_28429_;
                                            let _e7083_ = select(_e7069_, 0f, _e7082_);
                                            let _e7084_ = (_e7071_ != _e7071_);
                                            if _e7084_ {
                                                phi_28444_ = true;
                                            } else {
                                                phi_28444_ = (0f >= _e7071_);
                                            }
                                            let _e7087_ = phi_28444_;
                                            let _e7088_ = select(_e7071_, 0f, _e7087_);
                                            let _e7089_ = (_e7073_ != _e7073_);
                                            if _e7089_ {
                                                phi_28459_ = true;
                                            } else {
                                                phi_28459_ = (0f >= _e7073_);
                                            }
                                            let _e7092_ = phi_28459_;
                                            let _e7093_ = select(_e7073_, 0f, _e7092_);
                                            if (_e7078_ != _e7078_) {
                                                phi_28474_ = true;
                                            } else {
                                                phi_28474_ = (1f <= _e7078_);
                                            }
                                            let _e7097_ = phi_28474_;
                                            let _e7098_ = select(_e7078_, 1f, _e7097_);
                                            if (_e7083_ != _e7083_) {
                                                phi_28489_ = true;
                                            } else {
                                                phi_28489_ = (1f <= _e7083_);
                                            }
                                            let _e7102_ = phi_28489_;
                                            let _e7103_ = select(_e7083_, 1f, _e7102_);
                                            if (_e7088_ != _e7088_) {
                                                phi_28504_ = true;
                                            } else {
                                                phi_28504_ = (1f <= _e7088_);
                                            }
                                            let _e7107_ = phi_28504_;
                                            let _e7108_ = select(_e7088_, 1f, _e7107_);
                                            if (_e7093_ != _e7093_) {
                                                phi_28519_ = true;
                                            } else {
                                                phi_28519_ = (1f <= _e7093_);
                                            }
                                            let _e7112_ = phi_28519_;
                                            let _e7113_ = select(_e7093_, 1f, _e7112_);
                                            let _e7127_ = select(0f, _e7049_[0], (bitcast<f32>((bitcast<u32>(_e7049_[0]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e7129_ = select(0f, _e7049_[1], (bitcast<f32>((bitcast<u32>(_e7049_[1]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e7131_ = select(0f, _e7049_[2], (bitcast<f32>((bitcast<u32>(_e7049_[2]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e7133_ = select(0f, _e7049_[3], (bitcast<f32>((bitcast<u32>(_e7049_[3]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e7134_ = (_e7127_ != _e7127_);
                                            if _e7134_ {
                                                phi_28534_ = true;
                                            } else {
                                                phi_28534_ = (-4096f >= _e7127_);
                                            }
                                            let _e7137_ = phi_28534_;
                                            let _e7138_ = select(_e7127_, -4096f, _e7137_);
                                            let _e7139_ = (_e7129_ != _e7129_);
                                            if _e7139_ {
                                                phi_28549_ = true;
                                            } else {
                                                phi_28549_ = (-4096f >= _e7129_);
                                            }
                                            let _e7142_ = phi_28549_;
                                            let _e7143_ = select(_e7129_, -4096f, _e7142_);
                                            let _e7144_ = (_e7131_ != _e7131_);
                                            if _e7144_ {
                                                phi_28564_ = true;
                                            } else {
                                                phi_28564_ = (-4096f >= _e7131_);
                                            }
                                            let _e7147_ = phi_28564_;
                                            let _e7148_ = select(_e7131_, -4096f, _e7147_);
                                            let _e7149_ = (_e7133_ != _e7133_);
                                            if _e7149_ {
                                                phi_28579_ = true;
                                            } else {
                                                phi_28579_ = (-4096f >= _e7133_);
                                            }
                                            let _e7152_ = phi_28579_;
                                            let _e7153_ = select(_e7133_, -4096f, _e7152_);
                                            if (_e7138_ != _e7138_) {
                                                phi_28594_ = true;
                                            } else {
                                                phi_28594_ = (4096f <= _e7138_);
                                            }
                                            let _e7157_ = phi_28594_;
                                            let _e7158_ = select(_e7138_, 4096f, _e7157_);
                                            if (_e7143_ != _e7143_) {
                                                phi_28609_ = true;
                                            } else {
                                                phi_28609_ = (4096f <= _e7143_);
                                            }
                                            let _e7162_ = phi_28609_;
                                            let _e7163_ = select(_e7143_, 4096f, _e7162_);
                                            if (_e7148_ != _e7148_) {
                                                phi_28624_ = true;
                                            } else {
                                                phi_28624_ = (4096f <= _e7148_);
                                            }
                                            let _e7167_ = phi_28624_;
                                            let _e7168_ = select(_e7148_, 4096f, _e7167_);
                                            if (_e7153_ != _e7153_) {
                                                phi_28639_ = true;
                                            } else {
                                                phi_28639_ = (4096f <= _e7153_);
                                            }
                                            let _e7172_ = phi_28639_;
                                            let _e7173_ = select(_e7153_, 4096f, _e7172_);
                                            let _e7195_ = select(0f, _e6959_.member[0], (bitcast<f32>((bitcast<u32>(_e6959_.member[0]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e7197_ = select(0f, _e6959_.member[1], (bitcast<f32>((bitcast<u32>(_e6959_.member[1]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e7199_ = select(0f, _e6959_.member[2], (bitcast<f32>((bitcast<u32>(_e6959_.member[2]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e7201_ = select(0f, _e6959_.member[3], (bitcast<f32>((bitcast<u32>(_e6959_.member[3]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            if (_e7195_ != _e7195_) {
                                                phi_28654_ = true;
                                            } else {
                                                phi_28654_ = (-4096f >= _e7195_);
                                            }
                                            let _e7205_ = phi_28654_;
                                            let _e7206_ = select(_e7195_, -4096f, _e7205_);
                                            if (_e7197_ != _e7197_) {
                                                phi_28669_ = true;
                                            } else {
                                                phi_28669_ = (-4096f >= _e7197_);
                                            }
                                            let _e7210_ = phi_28669_;
                                            let _e7211_ = select(_e7197_, -4096f, _e7210_);
                                            if (_e7199_ != _e7199_) {
                                                phi_28684_ = true;
                                            } else {
                                                phi_28684_ = (-4096f >= _e7199_);
                                            }
                                            let _e7215_ = phi_28684_;
                                            let _e7216_ = select(_e7199_, -4096f, _e7215_);
                                            if (_e7201_ != _e7201_) {
                                                phi_28699_ = true;
                                            } else {
                                                phi_28699_ = (-4096f >= _e7201_);
                                            }
                                            let _e7220_ = phi_28699_;
                                            let _e7221_ = select(_e7201_, -4096f, _e7220_);
                                            if (_e7206_ != _e7206_) {
                                                phi_28714_ = true;
                                            } else {
                                                phi_28714_ = (4096f <= _e7206_);
                                            }
                                            let _e7225_ = phi_28714_;
                                            let _e7226_ = select(_e7206_, 4096f, _e7225_);
                                            if (_e7211_ != _e7211_) {
                                                phi_28729_ = true;
                                            } else {
                                                phi_28729_ = (4096f <= _e7211_);
                                            }
                                            let _e7230_ = phi_28729_;
                                            let _e7231_ = select(_e7211_, 4096f, _e7230_);
                                            if (_e7216_ != _e7216_) {
                                                phi_28744_ = true;
                                            } else {
                                                phi_28744_ = (4096f <= _e7216_);
                                            }
                                            let _e7235_ = phi_28744_;
                                            let _e7236_ = select(_e7216_, 4096f, _e7235_);
                                            if (_e7221_ != _e7221_) {
                                                phi_28759_ = true;
                                            } else {
                                                phi_28759_ = (4096f <= _e7221_);
                                            }
                                            let _e7240_ = phi_28759_;
                                            let _e7241_ = select(_e7221_, 4096f, _e7240_);
                                            let _e7242_ = array<f32, 4>(_e7226_, _e7231_, _e7236_, _e7241_);
                                            let _e7243_ = (_e7226_ * _e7226_);
                                            let _e7244_ = (_e7231_ * _e7231_);
                                            let _e7245_ = (_e7236_ * _e7236_);
                                            let _e7246_ = (_e7241_ * _e7241_);
                                            let _e7247_ = (_e7158_ * _e7158_);
                                            let _e7248_ = (_e7163_ * _e7163_);
                                            let _e7249_ = (_e7168_ * _e7168_);
                                            let _e7250_ = (_e7173_ * _e7173_);
                                            let _e7251_ = (1f + _e7243_);
                                            let _e7252_ = (1f + _e7244_);
                                            let _e7253_ = (1f + _e7245_);
                                            let _e7254_ = (1f + _e7246_);
                                            let _e7255_ = (1f + _e7247_);
                                            let _e7256_ = (1f + _e7248_);
                                            let _e7257_ = (1f + _e7249_);
                                            let _e7258_ = (1f + _e7250_);
                                            if (_e7251_ != _e7251_) {
                                                phi_28774_ = true;
                                            } else {
                                                phi_28774_ = (0.000000000001f >= _e7251_);
                                            }
                                            let _e7262_ = phi_28774_;
                                            let _e7263_ = select(_e7251_, 0.000000000001f, _e7262_);
                                            if (_e7252_ != _e7252_) {
                                                phi_28789_ = true;
                                            } else {
                                                phi_28789_ = (0.000000000001f >= _e7252_);
                                            }
                                            let _e7267_ = phi_28789_;
                                            let _e7268_ = select(_e7252_, 0.000000000001f, _e7267_);
                                            if (_e7253_ != _e7253_) {
                                                phi_28804_ = true;
                                            } else {
                                                phi_28804_ = (0.000000000001f >= _e7253_);
                                            }
                                            let _e7272_ = phi_28804_;
                                            let _e7273_ = select(_e7253_, 0.000000000001f, _e7272_);
                                            if (_e7254_ != _e7254_) {
                                                phi_28819_ = true;
                                            } else {
                                                phi_28819_ = (0.000000000001f >= _e7254_);
                                            }
                                            let _e7277_ = phi_28819_;
                                            let _e7278_ = select(_e7254_, 0.000000000001f, _e7277_);
                                            let _e7279_ = (_e7263_ * 0.5f);
                                            let _e7280_ = (_e7268_ * 0.5f);
                                            let _e7281_ = (_e7273_ * 0.5f);
                                            let _e7282_ = (_e7278_ * 0.5f);
                                            let _e7287_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e7263_) >> bitcast<u32>(1i))));
                                            let _e7292_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e7268_) >> bitcast<u32>(1i))));
                                            let _e7297_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e7273_) >> bitcast<u32>(1i))));
                                            let _e7302_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e7278_) >> bitcast<u32>(1i))));
                                            let _e7315_ = (_e7287_ * (1.5f - (_e7279_ * (_e7287_ * _e7287_))));
                                            let _e7316_ = (_e7292_ * (1.5f - (_e7280_ * (_e7292_ * _e7292_))));
                                            let _e7317_ = (_e7297_ * (1.5f - (_e7281_ * (_e7297_ * _e7297_))));
                                            let _e7318_ = (_e7302_ * (1.5f - (_e7282_ * (_e7302_ * _e7302_))));
                                            let _e7331_ = (_e7315_ * (1.5f - (_e7279_ * (_e7315_ * _e7315_))));
                                            let _e7332_ = (_e7316_ * (1.5f - (_e7280_ * (_e7316_ * _e7316_))));
                                            let _e7333_ = (_e7317_ * (1.5f - (_e7281_ * (_e7317_ * _e7317_))));
                                            let _e7334_ = (_e7318_ * (1.5f - (_e7282_ * (_e7318_ * _e7318_))));
                                            let _e7347_ = (_e7331_ * (1.5f - (_e7279_ * (_e7331_ * _e7331_))));
                                            let _e7348_ = (_e7332_ * (1.5f - (_e7280_ * (_e7332_ * _e7332_))));
                                            let _e7349_ = (_e7333_ * (1.5f - (_e7281_ * (_e7333_ * _e7333_))));
                                            let _e7350_ = (_e7334_ * (1.5f - (_e7282_ * (_e7334_ * _e7334_))));
                                            if (_e7255_ != _e7255_) {
                                                phi_28834_ = true;
                                            } else {
                                                phi_28834_ = (0.000000000001f >= _e7255_);
                                            }
                                            let _e7354_ = phi_28834_;
                                            let _e7355_ = select(_e7255_, 0.000000000001f, _e7354_);
                                            if (_e7256_ != _e7256_) {
                                                phi_28849_ = true;
                                            } else {
                                                phi_28849_ = (0.000000000001f >= _e7256_);
                                            }
                                            let _e7359_ = phi_28849_;
                                            let _e7360_ = select(_e7256_, 0.000000000001f, _e7359_);
                                            if (_e7257_ != _e7257_) {
                                                phi_28864_ = true;
                                            } else {
                                                phi_28864_ = (0.000000000001f >= _e7257_);
                                            }
                                            let _e7364_ = phi_28864_;
                                            let _e7365_ = select(_e7257_, 0.000000000001f, _e7364_);
                                            if (_e7258_ != _e7258_) {
                                                phi_28879_ = true;
                                            } else {
                                                phi_28879_ = (0.000000000001f >= _e7258_);
                                            }
                                            let _e7369_ = phi_28879_;
                                            let _e7370_ = select(_e7258_, 0.000000000001f, _e7369_);
                                            let _e7371_ = (_e7355_ * 0.5f);
                                            let _e7372_ = (_e7360_ * 0.5f);
                                            let _e7373_ = (_e7365_ * 0.5f);
                                            let _e7374_ = (_e7370_ * 0.5f);
                                            let _e7379_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e7355_) >> bitcast<u32>(1i))));
                                            let _e7384_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e7360_) >> bitcast<u32>(1i))));
                                            let _e7389_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e7365_) >> bitcast<u32>(1i))));
                                            let _e7394_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e7370_) >> bitcast<u32>(1i))));
                                            let _e7407_ = (_e7379_ * (1.5f - (_e7371_ * (_e7379_ * _e7379_))));
                                            let _e7408_ = (_e7384_ * (1.5f - (_e7372_ * (_e7384_ * _e7384_))));
                                            let _e7409_ = (_e7389_ * (1.5f - (_e7373_ * (_e7389_ * _e7389_))));
                                            let _e7410_ = (_e7394_ * (1.5f - (_e7374_ * (_e7394_ * _e7394_))));
                                            let _e7423_ = (_e7407_ * (1.5f - (_e7371_ * (_e7407_ * _e7407_))));
                                            let _e7424_ = (_e7408_ * (1.5f - (_e7372_ * (_e7408_ * _e7408_))));
                                            let _e7425_ = (_e7409_ * (1.5f - (_e7373_ * (_e7409_ * _e7409_))));
                                            let _e7426_ = (_e7410_ * (1.5f - (_e7374_ * (_e7410_ * _e7410_))));
                                            let _e7439_ = (_e7423_ * (1.5f - (_e7371_ * (_e7423_ * _e7423_))));
                                            let _e7440_ = (_e7424_ * (1.5f - (_e7372_ * (_e7424_ * _e7424_))));
                                            let _e7441_ = (_e7425_ * (1.5f - (_e7373_ * (_e7425_ * _e7425_))));
                                            let _e7442_ = (_e7426_ * (1.5f - (_e7374_ * (_e7426_ * _e7426_))));
                                            let _e7443_ = (_e7251_ * _e7347_);
                                            let _e7444_ = (_e7252_ * _e7348_);
                                            let _e7445_ = (_e7253_ * _e7349_);
                                            let _e7446_ = (_e7254_ * _e7350_);
                                            let _e7447_ = (_e7255_ * _e7439_);
                                            let _e7448_ = (_e7256_ * _e7440_);
                                            let _e7449_ = (_e7257_ * _e7441_);
                                            let _e7450_ = (_e7258_ * _e7442_);
                                            let _e7451_ = (_e7443_ + 1f);
                                            let _e7452_ = (_e7444_ + 1f);
                                            let _e7453_ = (_e7445_ + 1f);
                                            let _e7454_ = (_e7446_ + 1f);
                                            let _e7457_ = bitcast<f32>((2129859011u - bitcast<u32>(_e7451_)));
                                            let _e7460_ = bitcast<f32>((2129859011u - bitcast<u32>(_e7452_)));
                                            let _e7463_ = bitcast<f32>((2129859011u - bitcast<u32>(_e7453_)));
                                            let _e7466_ = bitcast<f32>((2129859011u - bitcast<u32>(_e7454_)));
                                            let _e7476_ = (_e7457_ + (_e7457_ * (1f - (_e7451_ * _e7457_))));
                                            let _e7478_ = (_e7460_ + (_e7460_ * (1f - (_e7452_ * _e7460_))));
                                            let _e7480_ = (_e7463_ + (_e7463_ * (1f - (_e7453_ * _e7463_))));
                                            let _e7482_ = (_e7466_ + (_e7466_ * (1f - (_e7454_ * _e7466_))));
                                            let _e7492_ = (_e7476_ + (_e7476_ * (1f - (_e7451_ * _e7476_))));
                                            let _e7494_ = (_e7478_ + (_e7478_ * (1f - (_e7452_ * _e7478_))));
                                            let _e7496_ = (_e7480_ + (_e7480_ * (1f - (_e7453_ * _e7480_))));
                                            let _e7498_ = (_e7482_ + (_e7482_ * (1f - (_e7454_ * _e7482_))));
                                            let _e7515_ = (_e7243_ * (_e7492_ + (_e7492_ * (1f - (_e7451_ * _e7492_)))));
                                            let _e7516_ = (_e7244_ * (_e7494_ + (_e7494_ * (1f - (_e7452_ * _e7494_)))));
                                            let _e7517_ = (_e7245_ * (_e7496_ + (_e7496_ * (1f - (_e7453_ * _e7496_)))));
                                            let _e7518_ = (_e7246_ * (_e7498_ + (_e7498_ * (1f - (_e7454_ * _e7498_)))));
                                            let _e7519_ = (_e7447_ + 1f);
                                            let _e7520_ = (_e7448_ + 1f);
                                            let _e7521_ = (_e7449_ + 1f);
                                            let _e7522_ = (_e7450_ + 1f);
                                            let _e7525_ = bitcast<f32>((2129859011u - bitcast<u32>(_e7519_)));
                                            let _e7528_ = bitcast<f32>((2129859011u - bitcast<u32>(_e7520_)));
                                            let _e7531_ = bitcast<f32>((2129859011u - bitcast<u32>(_e7521_)));
                                            let _e7534_ = bitcast<f32>((2129859011u - bitcast<u32>(_e7522_)));
                                            let _e7544_ = (_e7525_ + (_e7525_ * (1f - (_e7519_ * _e7525_))));
                                            let _e7546_ = (_e7528_ + (_e7528_ * (1f - (_e7520_ * _e7528_))));
                                            let _e7548_ = (_e7531_ + (_e7531_ * (1f - (_e7521_ * _e7531_))));
                                            let _e7550_ = (_e7534_ + (_e7534_ * (1f - (_e7522_ * _e7534_))));
                                            let _e7560_ = (_e7544_ + (_e7544_ * (1f - (_e7519_ * _e7544_))));
                                            let _e7562_ = (_e7546_ + (_e7546_ * (1f - (_e7520_ * _e7546_))));
                                            let _e7564_ = (_e7548_ + (_e7548_ * (1f - (_e7521_ * _e7548_))));
                                            let _e7566_ = (_e7550_ + (_e7550_ * (1f - (_e7522_ * _e7550_))));
                                            let _e7583_ = (_e7247_ * (_e7560_ + (_e7560_ * (1f - (_e7519_ * _e7560_)))));
                                            let _e7584_ = (_e7248_ * (_e7562_ + (_e7562_ * (1f - (_e7520_ * _e7562_)))));
                                            let _e7585_ = (_e7249_ * (_e7564_ + (_e7564_ * (1f - (_e7521_ * _e7564_)))));
                                            let _e7586_ = (_e7250_ * (_e7566_ + (_e7566_ * (1f - (_e7522_ * _e7566_)))));
                                            let _e7587_ = (_e7443_ + _e7447_);
                                            let _e7588_ = (_e7444_ + _e7448_);
                                            let _e7589_ = (_e7445_ + _e7449_);
                                            let _e7590_ = (_e7446_ + _e7450_);
                                            let _e7593_ = bitcast<f32>((2129859011u - bitcast<u32>(_e7587_)));
                                            let _e7596_ = bitcast<f32>((2129859011u - bitcast<u32>(_e7588_)));
                                            let _e7599_ = bitcast<f32>((2129859011u - bitcast<u32>(_e7589_)));
                                            let _e7602_ = bitcast<f32>((2129859011u - bitcast<u32>(_e7590_)));
                                            let _e7612_ = (_e7593_ + (_e7593_ * (1f - (_e7587_ * _e7593_))));
                                            let _e7614_ = (_e7596_ + (_e7596_ * (1f - (_e7588_ * _e7596_))));
                                            let _e7616_ = (_e7599_ + (_e7599_ * (1f - (_e7589_ * _e7599_))));
                                            let _e7618_ = (_e7602_ + (_e7602_ * (1f - (_e7590_ * _e7602_))));
                                            let _e7628_ = (_e7612_ + (_e7612_ * (1f - (_e7587_ * _e7612_))));
                                            let _e7630_ = (_e7614_ + (_e7614_ * (1f - (_e7588_ * _e7614_))));
                                            let _e7632_ = (_e7616_ + (_e7616_ * (1f - (_e7589_ * _e7616_))));
                                            let _e7634_ = (_e7618_ + (_e7618_ * (1f - (_e7590_ * _e7618_))));
                                            let _e7644_ = (_e7628_ + (_e7628_ * (1f - (_e7587_ * _e7628_))));
                                            let _e7646_ = (_e7630_ + (_e7630_ * (1f - (_e7588_ * _e7630_))));
                                            let _e7648_ = (_e7632_ + (_e7632_ * (1f - (_e7589_ * _e7632_))));
                                            let _e7650_ = (_e7634_ + (_e7634_ * (1f - (_e7590_ * _e7634_))));
                                            let _e7671_ = (((_e7226_ + _e7158_) * _e7644_) * (1f + (0.5f * (_e7347_ * _e7439_))));
                                            let _e7672_ = (((_e7231_ + _e7163_) * _e7646_) * (1f + (0.5f * (_e7348_ * _e7440_))));
                                            let _e7673_ = (((_e7236_ + _e7168_) * _e7648_) * (1f + (0.5f * (_e7349_ * _e7441_))));
                                            let _e7674_ = (((_e7241_ + _e7173_) * _e7650_) * (1f + (0.5f * (_e7350_ * _e7442_))));
                                            let _e7675_ = (_e7515_ + _e7583_);
                                            let _e7676_ = (_e7516_ + _e7584_);
                                            let _e7677_ = (_e7517_ + _e7585_);
                                            let _e7678_ = (_e7518_ + _e7586_);
                                            let _e7719_ = ((((((_e7675_ * (2f + _e7675_)) + ((_e7515_ * _e7583_) * (1f + _e7675_))) + (_e7226_ * _e7158_)) * _e7644_) * _e7347_) * _e7439_);
                                            let _e7720_ = ((((((_e7676_ * (2f + _e7676_)) + ((_e7516_ * _e7584_) * (1f + _e7676_))) + (_e7231_ * _e7163_)) * _e7646_) * _e7348_) * _e7440_);
                                            let _e7721_ = ((((((_e7677_ * (2f + _e7677_)) + ((_e7517_ * _e7585_) * (1f + _e7677_))) + (_e7236_ * _e7168_)) * _e7648_) * _e7349_) * _e7441_);
                                            let _e7722_ = ((((((_e7678_ * (2f + _e7678_)) + ((_e7518_ * _e7586_) * (1f + _e7678_))) + (_e7241_ * _e7173_)) * _e7650_) * _e7350_) * _e7442_);
                                            let _e7725_ = bitcast<f32>((bitcast<u32>(_e7158_) & 2147483647u));
                                            let _e7728_ = bitcast<f32>((bitcast<u32>(_e7163_) & 2147483647u));
                                            let _e7731_ = bitcast<f32>((bitcast<u32>(_e7168_) & 2147483647u));
                                            let _e7734_ = bitcast<f32>((bitcast<u32>(_e7173_) & 2147483647u));
                                            let _e7737_ = bitcast<f32>((bitcast<u32>(_e7226_) & 2147483647u));
                                            let _e7740_ = bitcast<f32>((bitcast<u32>(_e7231_) & 2147483647u));
                                            let _e7743_ = bitcast<f32>((bitcast<u32>(_e7236_) & 2147483647u));
                                            let _e7746_ = bitcast<f32>((bitcast<u32>(_e7241_) & 2147483647u));
                                            if (_e7725_ != _e7725_) {
                                                phi_28894_ = true;
                                            } else {
                                                phi_28894_ = (_e7737_ >= _e7725_);
                                            }
                                            let _e7750_ = phi_28894_;
                                            if (_e7728_ != _e7728_) {
                                                phi_28909_ = true;
                                            } else {
                                                phi_28909_ = (_e7740_ >= _e7728_);
                                            }
                                            let _e7755_ = phi_28909_;
                                            if (_e7731_ != _e7731_) {
                                                phi_28924_ = true;
                                            } else {
                                                phi_28924_ = (_e7743_ >= _e7731_);
                                            }
                                            let _e7760_ = phi_28924_;
                                            if (_e7734_ != _e7734_) {
                                                phi_28939_ = true;
                                            } else {
                                                phi_28939_ = (_e7746_ >= _e7734_);
                                            }
                                            let _e7765_ = phi_28939_;
                                            if (_e7671_ != _e7671_) {
                                                phi_28954_ = true;
                                            } else {
                                                phi_28954_ = (-1f >= _e7671_);
                                            }
                                            let _e7770_ = phi_28954_;
                                            let _e7771_ = select(_e7671_, -1f, _e7770_);
                                            if (_e7672_ != _e7672_) {
                                                phi_28969_ = true;
                                            } else {
                                                phi_28969_ = (-1f >= _e7672_);
                                            }
                                            let _e7775_ = phi_28969_;
                                            let _e7776_ = select(_e7672_, -1f, _e7775_);
                                            if (_e7673_ != _e7673_) {
                                                phi_28984_ = true;
                                            } else {
                                                phi_28984_ = (-1f >= _e7673_);
                                            }
                                            let _e7780_ = phi_28984_;
                                            let _e7781_ = select(_e7673_, -1f, _e7780_);
                                            if (_e7674_ != _e7674_) {
                                                phi_28999_ = true;
                                            } else {
                                                phi_28999_ = (-1f >= _e7674_);
                                            }
                                            let _e7785_ = phi_28999_;
                                            let _e7786_ = select(_e7674_, -1f, _e7785_);
                                            if (_e7771_ != _e7771_) {
                                                phi_29014_ = true;
                                            } else {
                                                phi_29014_ = (1f <= _e7771_);
                                            }
                                            let _e7790_ = phi_29014_;
                                            if (_e7776_ != _e7776_) {
                                                phi_29029_ = true;
                                            } else {
                                                phi_29029_ = (1f <= _e7776_);
                                            }
                                            let _e7795_ = phi_29029_;
                                            if (_e7781_ != _e7781_) {
                                                phi_29044_ = true;
                                            } else {
                                                phi_29044_ = (1f <= _e7781_);
                                            }
                                            let _e7800_ = phi_29044_;
                                            if (_e7786_ != _e7786_) {
                                                phi_29059_ = true;
                                            } else {
                                                phi_29059_ = (1f <= _e7786_);
                                            }
                                            let _e7805_ = phi_29059_;
                                            let _e7807_ = (select(_e7725_, _e7737_, _e7750_) <= 0f);
                                            let _e7808_ = select(select(_e7771_, 1f, _e7790_), 0f, _e7807_);
                                            let _e7809_ = (select(_e7728_, _e7740_, _e7755_) <= 0f);
                                            let _e7810_ = select(select(_e7776_, 1f, _e7795_), 0f, _e7809_);
                                            let _e7811_ = (select(_e7731_, _e7743_, _e7760_) <= 0f);
                                            let _e7812_ = select(select(_e7781_, 1f, _e7800_), 0f, _e7811_);
                                            let _e7813_ = (select(_e7734_, _e7746_, _e7765_) <= 0f);
                                            let _e7814_ = select(select(_e7786_, 1f, _e7805_), 0f, _e7813_);
                                            if (_e7719_ != _e7719_) {
                                                phi_29074_ = true;
                                            } else {
                                                phi_29074_ = (0f >= _e7719_);
                                            }
                                            let _e7819_ = phi_29074_;
                                            let _e7820_ = select(_e7719_, 0f, _e7819_);
                                            if (_e7720_ != _e7720_) {
                                                phi_29089_ = true;
                                            } else {
                                                phi_29089_ = (0f >= _e7720_);
                                            }
                                            let _e7824_ = phi_29089_;
                                            let _e7825_ = select(_e7720_, 0f, _e7824_);
                                            if (_e7721_ != _e7721_) {
                                                phi_29104_ = true;
                                            } else {
                                                phi_29104_ = (0f >= _e7721_);
                                            }
                                            let _e7829_ = phi_29104_;
                                            let _e7830_ = select(_e7721_, 0f, _e7829_);
                                            if (_e7722_ != _e7722_) {
                                                phi_29119_ = true;
                                            } else {
                                                phi_29119_ = (0f >= _e7722_);
                                            }
                                            let _e7834_ = phi_29119_;
                                            let _e7835_ = select(_e7722_, 0f, _e7834_);
                                            if (_e7820_ != _e7820_) {
                                                phi_29134_ = true;
                                            } else {
                                                phi_29134_ = (1f <= _e7820_);
                                            }
                                            let _e7839_ = phi_29134_;
                                            if (_e7825_ != _e7825_) {
                                                phi_29149_ = true;
                                            } else {
                                                phi_29149_ = (1f <= _e7825_);
                                            }
                                            let _e7844_ = phi_29149_;
                                            if (_e7830_ != _e7830_) {
                                                phi_29164_ = true;
                                            } else {
                                                phi_29164_ = (1f <= _e7830_);
                                            }
                                            let _e7849_ = phi_29164_;
                                            if (_e7835_ != _e7835_) {
                                                phi_29179_ = true;
                                            } else {
                                                phi_29179_ = (1f <= _e7835_);
                                            }
                                            let _e7854_ = phi_29179_;
                                            let _e7860_ = array<f32, 4>(select(select(_e7820_, 1f, _e7839_), 0f, _e7807_), select(select(_e7825_, 1f, _e7844_), 0f, _e7809_), select(select(_e7830_, 1f, _e7849_), 0f, _e7811_), select(select(_e7835_, 1f, _e7854_), 0f, _e7813_));
                                            if (_e7098_ <= 0f) {
                                                if (_e7103_ <= 0f) {
                                                    let _e7863_ = (_e7108_ <= 0f);
                                                    if _e7863_ {
                                                        phi_19492_ = (_e7113_ <= 0f);
                                                    } else {
                                                        phi_19492_ = bool();
                                                    }
                                                    let _e7866_ = phi_19492_;
                                                    phi_19494_ = _e7866_;
                                                    phi_19495_ = select(true, false, _e7863_);
                                                } else {
                                                    phi_19494_ = bool();
                                                    phi_19495_ = true;
                                                }
                                                let _e7869_ = phi_19494_;
                                                let _e7871_ = phi_19495_;
                                                phi_19496_ = _e7869_;
                                                phi_19497_ = _e7871_;
                                            } else {
                                                phi_19496_ = bool();
                                                phi_19497_ = true;
                                            }
                                            let _e7873_ = phi_19496_;
                                            let _e7875_ = phi_19497_;
                                            if select(_e7873_, false, _e7875_) {
                                                phi_20185_ = type_33_(type_32_(array<f32, 4>(_e7808_, _e7810_, _e7812_, _e7814_)), type_32_(_e7860_), type_32_(_e7242_));
                                            } else {
                                                if _e7134_ {
                                                    phi_29194_ = true;
                                                } else {
                                                    phi_29194_ = (-4096f >= _e7127_);
                                                }
                                                let _e7879_ = phi_29194_;
                                                let _e7880_ = select(_e7127_, -4096f, _e7879_);
                                                if _e7139_ {
                                                    phi_29209_ = true;
                                                } else {
                                                    phi_29209_ = (-4096f >= _e7129_);
                                                }
                                                let _e7883_ = phi_29209_;
                                                let _e7884_ = select(_e7129_, -4096f, _e7883_);
                                                if _e7144_ {
                                                    phi_29224_ = true;
                                                } else {
                                                    phi_29224_ = (-4096f >= _e7131_);
                                                }
                                                let _e7887_ = phi_29224_;
                                                let _e7888_ = select(_e7131_, -4096f, _e7887_);
                                                if _e7149_ {
                                                    phi_29239_ = true;
                                                } else {
                                                    phi_29239_ = (-4096f >= _e7133_);
                                                }
                                                let _e7891_ = phi_29239_;
                                                let _e7892_ = select(_e7133_, -4096f, _e7891_);
                                                if (_e7880_ != _e7880_) {
                                                    phi_29254_ = true;
                                                } else {
                                                    phi_29254_ = (4096f <= _e7880_);
                                                }
                                                let _e7896_ = phi_29254_;
                                                let _e7897_ = select(_e7880_, 4096f, _e7896_);
                                                if (_e7884_ != _e7884_) {
                                                    phi_29269_ = true;
                                                } else {
                                                    phi_29269_ = (4096f <= _e7884_);
                                                }
                                                let _e7901_ = phi_29269_;
                                                let _e7902_ = select(_e7884_, 4096f, _e7901_);
                                                if (_e7888_ != _e7888_) {
                                                    phi_29284_ = true;
                                                } else {
                                                    phi_29284_ = (4096f <= _e7888_);
                                                }
                                                let _e7906_ = phi_29284_;
                                                let _e7907_ = select(_e7888_, 4096f, _e7906_);
                                                if (_e7892_ != _e7892_) {
                                                    phi_29299_ = true;
                                                } else {
                                                    phi_29299_ = (4096f <= _e7892_);
                                                }
                                                let _e7911_ = phi_29299_;
                                                let _e7912_ = select(_e7892_, 4096f, _e7911_);
                                                let _e7926_ = select(0f, _e7897_, (bitcast<f32>((bitcast<u32>(_e7897_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                let _e7928_ = select(0f, _e7902_, (bitcast<f32>((bitcast<u32>(_e7902_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                let _e7930_ = select(0f, _e7907_, (bitcast<f32>((bitcast<u32>(_e7907_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                let _e7932_ = select(0f, _e7912_, (bitcast<f32>((bitcast<u32>(_e7912_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                if (_e7926_ != _e7926_) {
                                                    phi_29314_ = true;
                                                } else {
                                                    phi_29314_ = (-1000000000000000000f >= _e7926_);
                                                }
                                                let _e7936_ = phi_29314_;
                                                let _e7937_ = select(_e7926_, -1000000000000000000f, _e7936_);
                                                if (_e7928_ != _e7928_) {
                                                    phi_29329_ = true;
                                                } else {
                                                    phi_29329_ = (-1000000000000000000f >= _e7928_);
                                                }
                                                let _e7941_ = phi_29329_;
                                                let _e7942_ = select(_e7928_, -1000000000000000000f, _e7941_);
                                                if (_e7930_ != _e7930_) {
                                                    phi_29344_ = true;
                                                } else {
                                                    phi_29344_ = (-1000000000000000000f >= _e7930_);
                                                }
                                                let _e7946_ = phi_29344_;
                                                let _e7947_ = select(_e7930_, -1000000000000000000f, _e7946_);
                                                if (_e7932_ != _e7932_) {
                                                    phi_29359_ = true;
                                                } else {
                                                    phi_29359_ = (-1000000000000000000f >= _e7932_);
                                                }
                                                let _e7951_ = phi_29359_;
                                                let _e7952_ = select(_e7932_, -1000000000000000000f, _e7951_);
                                                if (_e7937_ != _e7937_) {
                                                    phi_29374_ = true;
                                                } else {
                                                    phi_29374_ = (1000000000000000000f <= _e7937_);
                                                }
                                                let _e7956_ = phi_29374_;
                                                let _e7957_ = select(_e7937_, 1000000000000000000f, _e7956_);
                                                if (_e7942_ != _e7942_) {
                                                    phi_29389_ = true;
                                                } else {
                                                    phi_29389_ = (1000000000000000000f <= _e7942_);
                                                }
                                                let _e7961_ = phi_29389_;
                                                let _e7962_ = select(_e7942_, 1000000000000000000f, _e7961_);
                                                if (_e7947_ != _e7947_) {
                                                    phi_29404_ = true;
                                                } else {
                                                    phi_29404_ = (1000000000000000000f <= _e7947_);
                                                }
                                                let _e7966_ = phi_29404_;
                                                let _e7967_ = select(_e7947_, 1000000000000000000f, _e7966_);
                                                if (_e7952_ != _e7952_) {
                                                    phi_29419_ = true;
                                                } else {
                                                    phi_29419_ = (1000000000000000000f <= _e7952_);
                                                }
                                                let _e7971_ = phi_29419_;
                                                let _e7972_ = select(_e7952_, 1000000000000000000f, _e7971_);
                                                let _e7974_ = select(0f, _e7226_, (_e7737_ <= 340282350000000000000000000000000000000f));
                                                let _e7976_ = select(0f, _e7231_, (_e7740_ <= 340282350000000000000000000000000000000f));
                                                let _e7978_ = select(0f, _e7236_, (_e7743_ <= 340282350000000000000000000000000000000f));
                                                let _e7980_ = select(0f, _e7241_, (_e7746_ <= 340282350000000000000000000000000000000f));
                                                if (_e7974_ != _e7974_) {
                                                    phi_29434_ = true;
                                                } else {
                                                    phi_29434_ = (-1000000000000000000f >= _e7974_);
                                                }
                                                let _e7984_ = phi_29434_;
                                                let _e7985_ = select(_e7974_, -1000000000000000000f, _e7984_);
                                                if (_e7976_ != _e7976_) {
                                                    phi_29449_ = true;
                                                } else {
                                                    phi_29449_ = (-1000000000000000000f >= _e7976_);
                                                }
                                                let _e7989_ = phi_29449_;
                                                let _e7990_ = select(_e7976_, -1000000000000000000f, _e7989_);
                                                if (_e7978_ != _e7978_) {
                                                    phi_29464_ = true;
                                                } else {
                                                    phi_29464_ = (-1000000000000000000f >= _e7978_);
                                                }
                                                let _e7994_ = phi_29464_;
                                                let _e7995_ = select(_e7978_, -1000000000000000000f, _e7994_);
                                                if (_e7980_ != _e7980_) {
                                                    phi_29479_ = true;
                                                } else {
                                                    phi_29479_ = (-1000000000000000000f >= _e7980_);
                                                }
                                                let _e7999_ = phi_29479_;
                                                let _e8000_ = select(_e7980_, -1000000000000000000f, _e7999_);
                                                if (_e7985_ != _e7985_) {
                                                    phi_29494_ = true;
                                                } else {
                                                    phi_29494_ = (1000000000000000000f <= _e7985_);
                                                }
                                                let _e8004_ = phi_29494_;
                                                let _e8005_ = select(_e7985_, 1000000000000000000f, _e8004_);
                                                if (_e7990_ != _e7990_) {
                                                    phi_29509_ = true;
                                                } else {
                                                    phi_29509_ = (1000000000000000000f <= _e7990_);
                                                }
                                                let _e8009_ = phi_29509_;
                                                let _e8010_ = select(_e7990_, 1000000000000000000f, _e8009_);
                                                if (_e7995_ != _e7995_) {
                                                    phi_29524_ = true;
                                                } else {
                                                    phi_29524_ = (1000000000000000000f <= _e7995_);
                                                }
                                                let _e8014_ = phi_29524_;
                                                let _e8015_ = select(_e7995_, 1000000000000000000f, _e8014_);
                                                if (_e8000_ != _e8000_) {
                                                    phi_29539_ = true;
                                                } else {
                                                    phi_29539_ = (1000000000000000000f <= _e8000_);
                                                }
                                                let _e8019_ = phi_29539_;
                                                let _e8020_ = select(_e8000_, 1000000000000000000f, _e8019_);
                                                let _e8021_ = (_e7957_ != _e7957_);
                                                if _e8021_ {
                                                    phi_29554_ = true;
                                                } else {
                                                    phi_29554_ = (_e8005_ <= _e7957_);
                                                }
                                                let _e8024_ = phi_29554_;
                                                let _e8025_ = select(_e7957_, _e8005_, _e8024_);
                                                let _e8026_ = (_e7962_ != _e7962_);
                                                if _e8026_ {
                                                    phi_29569_ = true;
                                                } else {
                                                    phi_29569_ = (_e8010_ <= _e7962_);
                                                }
                                                let _e8029_ = phi_29569_;
                                                let _e8030_ = select(_e7962_, _e8010_, _e8029_);
                                                let _e8031_ = (_e7967_ != _e7967_);
                                                if _e8031_ {
                                                    phi_29584_ = true;
                                                } else {
                                                    phi_29584_ = (_e8015_ <= _e7967_);
                                                }
                                                let _e8034_ = phi_29584_;
                                                let _e8035_ = select(_e7967_, _e8015_, _e8034_);
                                                let _e8036_ = (_e7972_ != _e7972_);
                                                if _e8036_ {
                                                    phi_29599_ = true;
                                                } else {
                                                    phi_29599_ = (_e8020_ <= _e7972_);
                                                }
                                                let _e8039_ = phi_29599_;
                                                let _e8040_ = select(_e7972_, _e8020_, _e8039_);
                                                if _e8021_ {
                                                    phi_29614_ = true;
                                                } else {
                                                    phi_29614_ = (_e8005_ >= _e7957_);
                                                }
                                                let _e8043_ = phi_29614_;
                                                let _e8044_ = select(_e7957_, _e8005_, _e8043_);
                                                if _e8026_ {
                                                    phi_29629_ = true;
                                                } else {
                                                    phi_29629_ = (_e8010_ >= _e7962_);
                                                }
                                                let _e8047_ = phi_29629_;
                                                let _e8048_ = select(_e7962_, _e8010_, _e8047_);
                                                if _e8031_ {
                                                    phi_29644_ = true;
                                                } else {
                                                    phi_29644_ = (_e8015_ >= _e7967_);
                                                }
                                                let _e8051_ = phi_29644_;
                                                let _e8052_ = select(_e7967_, _e8015_, _e8051_);
                                                if _e8036_ {
                                                    phi_29659_ = true;
                                                } else {
                                                    phi_29659_ = (_e8020_ >= _e7972_);
                                                }
                                                let _e8055_ = phi_29659_;
                                                let _e8056_ = select(_e7972_, _e8020_, _e8055_);
                                                if (_e8025_ != _e8025_) {
                                                    phi_29674_ = true;
                                                } else {
                                                    phi_29674_ = (-1f >= _e8025_);
                                                }
                                                let _e8060_ = phi_29674_;
                                                let _e8061_ = select(_e8025_, -1f, _e8060_);
                                                if (_e8030_ != _e8030_) {
                                                    phi_29689_ = true;
                                                } else {
                                                    phi_29689_ = (-1f >= _e8030_);
                                                }
                                                let _e8065_ = phi_29689_;
                                                let _e8066_ = select(_e8030_, -1f, _e8065_);
                                                if (_e8035_ != _e8035_) {
                                                    phi_29704_ = true;
                                                } else {
                                                    phi_29704_ = (-1f >= _e8035_);
                                                }
                                                let _e8070_ = phi_29704_;
                                                let _e8071_ = select(_e8035_, -1f, _e8070_);
                                                if (_e8040_ != _e8040_) {
                                                    phi_29719_ = true;
                                                } else {
                                                    phi_29719_ = (-1f >= _e8040_);
                                                }
                                                let _e8075_ = phi_29719_;
                                                let _e8076_ = select(_e8040_, -1f, _e8075_);
                                                if (_e8061_ != _e8061_) {
                                                    phi_29734_ = true;
                                                } else {
                                                    phi_29734_ = (1f <= _e8061_);
                                                }
                                                let _e8080_ = phi_29734_;
                                                let _e8081_ = select(_e8061_, 1f, _e8080_);
                                                if (_e8066_ != _e8066_) {
                                                    phi_29749_ = true;
                                                } else {
                                                    phi_29749_ = (1f <= _e8066_);
                                                }
                                                let _e8085_ = phi_29749_;
                                                let _e8086_ = select(_e8066_, 1f, _e8085_);
                                                if (_e8071_ != _e8071_) {
                                                    phi_29764_ = true;
                                                } else {
                                                    phi_29764_ = (1f <= _e8071_);
                                                }
                                                let _e8090_ = phi_29764_;
                                                let _e8091_ = select(_e8071_, 1f, _e8090_);
                                                if (_e8076_ != _e8076_) {
                                                    phi_29779_ = true;
                                                } else {
                                                    phi_29779_ = (1f <= _e8076_);
                                                }
                                                let _e8095_ = phi_29779_;
                                                let _e8096_ = select(_e8076_, 1f, _e8095_);
                                                if (_e8044_ != _e8044_) {
                                                    phi_29794_ = true;
                                                } else {
                                                    phi_29794_ = (-1f >= _e8044_);
                                                }
                                                let _e8100_ = phi_29794_;
                                                let _e8101_ = select(_e8044_, -1f, _e8100_);
                                                if (_e8048_ != _e8048_) {
                                                    phi_29809_ = true;
                                                } else {
                                                    phi_29809_ = (-1f >= _e8048_);
                                                }
                                                let _e8105_ = phi_29809_;
                                                let _e8106_ = select(_e8048_, -1f, _e8105_);
                                                if (_e8052_ != _e8052_) {
                                                    phi_29824_ = true;
                                                } else {
                                                    phi_29824_ = (-1f >= _e8052_);
                                                }
                                                let _e8110_ = phi_29824_;
                                                let _e8111_ = select(_e8052_, -1f, _e8110_);
                                                if (_e8056_ != _e8056_) {
                                                    phi_29839_ = true;
                                                } else {
                                                    phi_29839_ = (-1f >= _e8056_);
                                                }
                                                let _e8115_ = phi_29839_;
                                                let _e8116_ = select(_e8056_, -1f, _e8115_);
                                                if (_e8101_ != _e8101_) {
                                                    phi_29854_ = true;
                                                } else {
                                                    phi_29854_ = (1f <= _e8101_);
                                                }
                                                let _e8120_ = phi_29854_;
                                                let _e8121_ = select(_e8101_, 1f, _e8120_);
                                                if (_e8106_ != _e8106_) {
                                                    phi_29869_ = true;
                                                } else {
                                                    phi_29869_ = (1f <= _e8106_);
                                                }
                                                let _e8125_ = phi_29869_;
                                                let _e8126_ = select(_e8106_, 1f, _e8125_);
                                                if (_e8111_ != _e8111_) {
                                                    phi_29884_ = true;
                                                } else {
                                                    phi_29884_ = (1f <= _e8111_);
                                                }
                                                let _e8130_ = phi_29884_;
                                                let _e8131_ = select(_e8111_, 1f, _e8130_);
                                                if (_e8116_ != _e8116_) {
                                                    phi_29899_ = true;
                                                } else {
                                                    phi_29899_ = (1f <= _e8116_);
                                                }
                                                let _e8135_ = phi_29899_;
                                                let _e8136_ = select(_e8116_, 1f, _e8135_);
                                                let _e8141_ = (0.5f * (_e8121_ + _e8081_));
                                                let _e8142_ = (0.5f * (_e8126_ + _e8086_));
                                                let _e8143_ = (0.5f * (_e8131_ + _e8091_));
                                                let _e8144_ = (0.5f * (_e8136_ + _e8096_));
                                                let _e8145_ = (_e8121_ - _e8081_);
                                                let _e8146_ = (_e8126_ - _e8086_);
                                                let _e8147_ = (_e8131_ - _e8091_);
                                                let _e8148_ = (_e8136_ - _e8096_);
                                                let _e8149_ = (0.5f * _e8145_);
                                                let _e8150_ = (0.5f * _e8146_);
                                                let _e8151_ = (0.5f * _e8147_);
                                                let _e8152_ = (0.5f * _e8148_);
                                                let _e8153_ = (_e8141_ * _e8141_);
                                                let _e8154_ = (_e8142_ * _e8142_);
                                                let _e8155_ = (_e8143_ * _e8143_);
                                                let _e8156_ = (_e8144_ * _e8144_);
                                                let _e8157_ = (_e8149_ * _e8149_);
                                                let _e8158_ = (_e8150_ * _e8150_);
                                                let _e8159_ = (_e8151_ * _e8151_);
                                                let _e8160_ = (_e8152_ * _e8152_);
                                                if (_e8145_ != _e8145_) {
                                                    phi_29914_ = true;
                                                } else {
                                                    phi_29914_ = (0f >= _e8145_);
                                                }
                                                let _e8164_ = phi_29914_;
                                                if (_e8146_ != _e8146_) {
                                                    phi_29929_ = true;
                                                } else {
                                                    phi_29929_ = (0f >= _e8146_);
                                                }
                                                let _e8169_ = phi_29929_;
                                                if (_e8147_ != _e8147_) {
                                                    phi_29944_ = true;
                                                } else {
                                                    phi_29944_ = (0f >= _e8147_);
                                                }
                                                let _e8174_ = phi_29944_;
                                                if (_e8148_ != _e8148_) {
                                                    phi_29959_ = true;
                                                } else {
                                                    phi_29959_ = (0f >= _e8148_);
                                                }
                                                let _e8179_ = phi_29959_;
                                                let _e8181_ = (_e8044_ - _e8025_);
                                                let _e8182_ = (_e8048_ - _e8030_);
                                                let _e8183_ = (_e8052_ - _e8035_);
                                                let _e8184_ = (_e8056_ - _e8040_);
                                                let _e8187_ = bitcast<f32>((bitcast<u32>(_e7957_) & 2147483647u));
                                                let _e8190_ = bitcast<f32>((bitcast<u32>(_e7962_) & 2147483647u));
                                                let _e8193_ = bitcast<f32>((bitcast<u32>(_e7967_) & 2147483647u));
                                                let _e8196_ = bitcast<f32>((bitcast<u32>(_e7972_) & 2147483647u));
                                                let _e8199_ = bitcast<f32>((bitcast<u32>(_e8005_) & 2147483647u));
                                                let _e8202_ = bitcast<f32>((bitcast<u32>(_e8010_) & 2147483647u));
                                                let _e8205_ = bitcast<f32>((bitcast<u32>(_e8015_) & 2147483647u));
                                                let _e8208_ = bitcast<f32>((bitcast<u32>(_e8020_) & 2147483647u));
                                                if (_e8187_ != _e8187_) {
                                                    phi_30214_ = true;
                                                } else {
                                                    phi_30214_ = (_e8199_ >= _e8187_);
                                                }
                                                let _e8212_ = phi_30214_;
                                                let _e8213_ = select(_e8187_, _e8199_, _e8212_);
                                                if (_e8190_ != _e8190_) {
                                                    phi_30229_ = true;
                                                } else {
                                                    phi_30229_ = (_e8202_ >= _e8190_);
                                                }
                                                let _e8217_ = phi_30229_;
                                                let _e8218_ = select(_e8190_, _e8202_, _e8217_);
                                                if (_e8193_ != _e8193_) {
                                                    phi_30244_ = true;
                                                } else {
                                                    phi_30244_ = (_e8205_ >= _e8193_);
                                                }
                                                let _e8222_ = phi_30244_;
                                                let _e8223_ = select(_e8193_, _e8205_, _e8222_);
                                                if (_e8196_ != _e8196_) {
                                                    phi_30259_ = true;
                                                } else {
                                                    phi_30259_ = (_e8208_ >= _e8196_);
                                                }
                                                let _e8227_ = phi_30259_;
                                                let _e8228_ = select(_e8196_, _e8208_, _e8227_);
                                                let _e8233_ = (1f - (_e8153_ + _e8157_));
                                                let _e8234_ = (1f - (_e8154_ + _e8158_));
                                                let _e8235_ = (1f - (_e8155_ + _e8159_));
                                                let _e8236_ = (1f - (_e8156_ + _e8160_));
                                                let _e8262_ = select(((_e8141_ * _e8233_) * ((_e8233_ * _e8233_) + ((4f * _e8153_) * _e8157_))), 0f, (_e8213_ <= 0f));
                                                let _e8264_ = select(((_e8142_ * _e8234_) * ((_e8234_ * _e8234_) + ((4f * _e8154_) * _e8158_))), 0f, (_e8218_ <= 0f));
                                                let _e8266_ = select(((_e8143_ * _e8235_) * ((_e8235_ * _e8235_) + ((4f * _e8155_) * _e8159_))), 0f, (_e8223_ <= 0f));
                                                let _e8268_ = select(((_e8144_ * _e8236_) * ((_e8236_ * _e8236_) + ((4f * _e8156_) * _e8160_))), 0f, (_e8228_ <= 0f));
                                                if (_e8213_ <= 1f) {
                                                    if (_e8218_ <= 1f) {
                                                        let _e8272_ = (_e8223_ <= 1f);
                                                        if _e8272_ {
                                                            phi_19907_ = (_e8228_ <= 1f);
                                                        } else {
                                                            phi_19907_ = bool();
                                                        }
                                                        let _e8275_ = phi_19907_;
                                                        phi_19909_ = _e8275_;
                                                        phi_19910_ = select(true, false, _e8272_);
                                                    } else {
                                                        phi_19909_ = bool();
                                                        phi_19910_ = true;
                                                    }
                                                    let _e8278_ = phi_19909_;
                                                    let _e8280_ = phi_19910_;
                                                    phi_19911_ = _e8278_;
                                                    phi_19912_ = _e8280_;
                                                } else {
                                                    phi_19911_ = bool();
                                                    phi_19912_ = true;
                                                }
                                                let _e8282_ = phi_19911_;
                                                let _e8284_ = phi_19912_;
                                                if select(_e8282_, false, _e8284_) {
                                                    phi_20149_ = type_32_(array<f32, 4>(_e8262_, _e8264_, _e8266_, _e8268_));
                                                } else {
                                                    if (_e8181_ != _e8181_) {
                                                        phi_30274_ = true;
                                                    } else {
                                                        phi_30274_ = (0.000001f >= _e8181_);
                                                    }
                                                    let _e8289_ = phi_30274_;
                                                    let _e8290_ = select(_e8181_, 0.000001f, _e8289_);
                                                    if (_e8182_ != _e8182_) {
                                                        phi_30289_ = true;
                                                    } else {
                                                        phi_30289_ = (0.000001f >= _e8182_);
                                                    }
                                                    let _e8294_ = phi_30289_;
                                                    let _e8295_ = select(_e8182_, 0.000001f, _e8294_);
                                                    if (_e8183_ != _e8183_) {
                                                        phi_30304_ = true;
                                                    } else {
                                                        phi_30304_ = (0.000001f >= _e8183_);
                                                    }
                                                    let _e8299_ = phi_30304_;
                                                    let _e8300_ = select(_e8183_, 0.000001f, _e8299_);
                                                    if (_e8184_ != _e8184_) {
                                                        phi_30319_ = true;
                                                    } else {
                                                        phi_30319_ = (0.000001f >= _e8184_);
                                                    }
                                                    let _e8304_ = phi_30319_;
                                                    let _e8305_ = select(_e8184_, 0.000001f, _e8304_);
                                                    let _e8308_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8290_)));
                                                    let _e8311_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8295_)));
                                                    let _e8314_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8300_)));
                                                    let _e8317_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8305_)));
                                                    let _e8327_ = (_e8308_ + (_e8308_ * (1f - (_e8290_ * _e8308_))));
                                                    let _e8329_ = (_e8311_ + (_e8311_ * (1f - (_e8295_ * _e8311_))));
                                                    let _e8331_ = (_e8314_ + (_e8314_ * (1f - (_e8300_ * _e8314_))));
                                                    let _e8333_ = (_e8317_ + (_e8317_ * (1f - (_e8305_ * _e8317_))));
                                                    phi_20149_ = type_32_(array<f32, 4>(select(select(select(_e8262_, ((select(_e8145_, 0f, _e8164_) * _e8262_) * (_e8327_ + (_e8327_ * (1f - (_e8290_ * _e8327_))))), (select((select(0f, 1f, (-1f <= _e8025_)) * select(0f, 1f, (_e8044_ <= 1f))), 1f, (_e8181_ <= 0.000001f)) <= 0f)), 0f, (1f <= _e8025_)), 0f, (_e8044_ <= -1f)), select(select(select(_e8264_, ((select(_e8146_, 0f, _e8169_) * _e8264_) * (_e8329_ + (_e8329_ * (1f - (_e8295_ * _e8329_))))), (select((select(0f, 1f, (-1f <= _e8030_)) * select(0f, 1f, (_e8048_ <= 1f))), 1f, (_e8182_ <= 0.000001f)) <= 0f)), 0f, (1f <= _e8030_)), 0f, (_e8048_ <= -1f)), select(select(select(_e8266_, ((select(_e8147_, 0f, _e8174_) * _e8266_) * (_e8331_ + (_e8331_ * (1f - (_e8300_ * _e8331_))))), (select((select(0f, 1f, (-1f <= _e8035_)) * select(0f, 1f, (_e8052_ <= 1f))), 1f, (_e8183_ <= 0.000001f)) <= 0f)), 0f, (1f <= _e8035_)), 0f, (_e8052_ <= -1f)), select(select(select(_e8268_, ((select(_e8148_, 0f, _e8179_) * _e8268_) * (_e8333_ + (_e8333_ * (1f - (_e8305_ * _e8333_))))), (select((select(0f, 1f, (-1f <= _e8040_)) * select(0f, 1f, (_e8056_ <= 1f))), 1f, (_e8184_ <= 0.000001f)) <= 0f)), 0f, (1f <= _e8040_)), 0f, (_e8056_ <= -1f))));
                                                }
                                                let _e8414_ = phi_20149_;
                                                phi_20185_ = type_33_(type_32_(array<f32, 4>(((_e7808_ * (1f - _e7098_)) + (_e7098_ * _e8414_.member[0])), ((_e7810_ * (1f - _e7103_)) + (_e7103_ * _e8414_.member[1])), ((_e7812_ * (1f - _e7108_)) + (_e7108_ * _e8414_.member[2])), ((_e7814_ * (1f - _e7113_)) + (_e7113_ * _e8414_.member[3])))), type_32_(_e7860_), type_32_(_e7242_));
                                            }
                                            let _e8449_ = phi_20185_;
                                            let _e8452_ = local_20_;
                                            if _e7074_ {
                                                phi_30334_ = true;
                                            } else {
                                                phi_30334_ = (0f >= _e7067_);
                                            }
                                            let _e8459_ = phi_30334_;
                                            let _e8460_ = select(_e7067_, 0f, _e8459_);
                                            if _e7079_ {
                                                phi_30349_ = true;
                                            } else {
                                                phi_30349_ = (0f >= _e7069_);
                                            }
                                            let _e8463_ = phi_30349_;
                                            let _e8464_ = select(_e7069_, 0f, _e8463_);
                                            if _e7084_ {
                                                phi_30364_ = true;
                                            } else {
                                                phi_30364_ = (0f >= _e7071_);
                                            }
                                            let _e8467_ = phi_30364_;
                                            let _e8468_ = select(_e7071_, 0f, _e8467_);
                                            if _e7089_ {
                                                phi_30379_ = true;
                                            } else {
                                                phi_30379_ = (0f >= _e7073_);
                                            }
                                            let _e8471_ = phi_30379_;
                                            let _e8472_ = select(_e7073_, 0f, _e8471_);
                                            if (_e8460_ != _e8460_) {
                                                phi_30394_ = true;
                                            } else {
                                                phi_30394_ = (1f <= _e8460_);
                                            }
                                            let _e8476_ = phi_30394_;
                                            let _e8477_ = select(_e8460_, 1f, _e8476_);
                                            if (_e8464_ != _e8464_) {
                                                phi_30409_ = true;
                                            } else {
                                                phi_30409_ = (1f <= _e8464_);
                                            }
                                            let _e8481_ = phi_30409_;
                                            let _e8482_ = select(_e8464_, 1f, _e8481_);
                                            if (_e8468_ != _e8468_) {
                                                phi_30424_ = true;
                                            } else {
                                                phi_30424_ = (1f <= _e8468_);
                                            }
                                            let _e8486_ = phi_30424_;
                                            let _e8487_ = select(_e8468_, 1f, _e8486_);
                                            if (_e8472_ != _e8472_) {
                                                phi_30439_ = true;
                                            } else {
                                                phi_30439_ = (1f <= _e8472_);
                                            }
                                            let _e8491_ = phi_30439_;
                                            let _e8492_ = select(_e8472_, 1f, _e8491_);
                                            let _e8506_ = select(0f, _e8452_[0], (bitcast<f32>((bitcast<u32>(_e8452_[0]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e8508_ = select(0f, _e8452_[1], (bitcast<f32>((bitcast<u32>(_e8452_[1]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e8510_ = select(0f, _e8452_[2], (bitcast<f32>((bitcast<u32>(_e8452_[2]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e8512_ = select(0f, _e8452_[3], (bitcast<f32>((bitcast<u32>(_e8452_[3]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e8513_ = (_e8506_ != _e8506_);
                                            if _e8513_ {
                                                phi_30454_ = true;
                                            } else {
                                                phi_30454_ = (-4096f >= _e8506_);
                                            }
                                            let _e8516_ = phi_30454_;
                                            let _e8517_ = select(_e8506_, -4096f, _e8516_);
                                            let _e8518_ = (_e8508_ != _e8508_);
                                            if _e8518_ {
                                                phi_30469_ = true;
                                            } else {
                                                phi_30469_ = (-4096f >= _e8508_);
                                            }
                                            let _e8521_ = phi_30469_;
                                            let _e8522_ = select(_e8508_, -4096f, _e8521_);
                                            let _e8523_ = (_e8510_ != _e8510_);
                                            if _e8523_ {
                                                phi_30484_ = true;
                                            } else {
                                                phi_30484_ = (-4096f >= _e8510_);
                                            }
                                            let _e8526_ = phi_30484_;
                                            let _e8527_ = select(_e8510_, -4096f, _e8526_);
                                            let _e8528_ = (_e8512_ != _e8512_);
                                            if _e8528_ {
                                                phi_30499_ = true;
                                            } else {
                                                phi_30499_ = (-4096f >= _e8512_);
                                            }
                                            let _e8531_ = phi_30499_;
                                            let _e8532_ = select(_e8512_, -4096f, _e8531_);
                                            if (_e8517_ != _e8517_) {
                                                phi_30514_ = true;
                                            } else {
                                                phi_30514_ = (4096f <= _e8517_);
                                            }
                                            let _e8536_ = phi_30514_;
                                            let _e8537_ = select(_e8517_, 4096f, _e8536_);
                                            if (_e8522_ != _e8522_) {
                                                phi_30529_ = true;
                                            } else {
                                                phi_30529_ = (4096f <= _e8522_);
                                            }
                                            let _e8541_ = phi_30529_;
                                            let _e8542_ = select(_e8522_, 4096f, _e8541_);
                                            if (_e8527_ != _e8527_) {
                                                phi_30544_ = true;
                                            } else {
                                                phi_30544_ = (4096f <= _e8527_);
                                            }
                                            let _e8546_ = phi_30544_;
                                            let _e8547_ = select(_e8527_, 4096f, _e8546_);
                                            if (_e8532_ != _e8532_) {
                                                phi_30559_ = true;
                                            } else {
                                                phi_30559_ = (4096f <= _e8532_);
                                            }
                                            let _e8551_ = phi_30559_;
                                            let _e8552_ = select(_e8532_, 4096f, _e8551_);
                                            let _e8574_ = select(0f, _e6957_.member[0], (bitcast<f32>((bitcast<u32>(_e6957_.member[0]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e8576_ = select(0f, _e6957_.member[1], (bitcast<f32>((bitcast<u32>(_e6957_.member[1]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e8578_ = select(0f, _e6957_.member[2], (bitcast<f32>((bitcast<u32>(_e6957_.member[2]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e8580_ = select(0f, _e6957_.member[3], (bitcast<f32>((bitcast<u32>(_e6957_.member[3]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            if (_e8574_ != _e8574_) {
                                                phi_30574_ = true;
                                            } else {
                                                phi_30574_ = (-4096f >= _e8574_);
                                            }
                                            let _e8584_ = phi_30574_;
                                            let _e8585_ = select(_e8574_, -4096f, _e8584_);
                                            if (_e8576_ != _e8576_) {
                                                phi_30589_ = true;
                                            } else {
                                                phi_30589_ = (-4096f >= _e8576_);
                                            }
                                            let _e8589_ = phi_30589_;
                                            let _e8590_ = select(_e8576_, -4096f, _e8589_);
                                            if (_e8578_ != _e8578_) {
                                                phi_30604_ = true;
                                            } else {
                                                phi_30604_ = (-4096f >= _e8578_);
                                            }
                                            let _e8594_ = phi_30604_;
                                            let _e8595_ = select(_e8578_, -4096f, _e8594_);
                                            if (_e8580_ != _e8580_) {
                                                phi_30619_ = true;
                                            } else {
                                                phi_30619_ = (-4096f >= _e8580_);
                                            }
                                            let _e8599_ = phi_30619_;
                                            let _e8600_ = select(_e8580_, -4096f, _e8599_);
                                            if (_e8585_ != _e8585_) {
                                                phi_30634_ = true;
                                            } else {
                                                phi_30634_ = (4096f <= _e8585_);
                                            }
                                            let _e8604_ = phi_30634_;
                                            let _e8605_ = select(_e8585_, 4096f, _e8604_);
                                            if (_e8590_ != _e8590_) {
                                                phi_30649_ = true;
                                            } else {
                                                phi_30649_ = (4096f <= _e8590_);
                                            }
                                            let _e8609_ = phi_30649_;
                                            let _e8610_ = select(_e8590_, 4096f, _e8609_);
                                            if (_e8595_ != _e8595_) {
                                                phi_30664_ = true;
                                            } else {
                                                phi_30664_ = (4096f <= _e8595_);
                                            }
                                            let _e8614_ = phi_30664_;
                                            let _e8615_ = select(_e8595_, 4096f, _e8614_);
                                            if (_e8600_ != _e8600_) {
                                                phi_30679_ = true;
                                            } else {
                                                phi_30679_ = (4096f <= _e8600_);
                                            }
                                            let _e8619_ = phi_30679_;
                                            let _e8620_ = select(_e8600_, 4096f, _e8619_);
                                            let _e8621_ = array<f32, 4>(_e8605_, _e8610_, _e8615_, _e8620_);
                                            let _e8622_ = (_e8605_ * _e8605_);
                                            let _e8623_ = (_e8610_ * _e8610_);
                                            let _e8624_ = (_e8615_ * _e8615_);
                                            let _e8625_ = (_e8620_ * _e8620_);
                                            let _e8626_ = (_e8537_ * _e8537_);
                                            let _e8627_ = (_e8542_ * _e8542_);
                                            let _e8628_ = (_e8547_ * _e8547_);
                                            let _e8629_ = (_e8552_ * _e8552_);
                                            let _e8630_ = (1f + _e8622_);
                                            let _e8631_ = (1f + _e8623_);
                                            let _e8632_ = (1f + _e8624_);
                                            let _e8633_ = (1f + _e8625_);
                                            let _e8634_ = (1f + _e8626_);
                                            let _e8635_ = (1f + _e8627_);
                                            let _e8636_ = (1f + _e8628_);
                                            let _e8637_ = (1f + _e8629_);
                                            if (_e8630_ != _e8630_) {
                                                phi_30694_ = true;
                                            } else {
                                                phi_30694_ = (0.000000000001f >= _e8630_);
                                            }
                                            let _e8641_ = phi_30694_;
                                            let _e8642_ = select(_e8630_, 0.000000000001f, _e8641_);
                                            if (_e8631_ != _e8631_) {
                                                phi_30709_ = true;
                                            } else {
                                                phi_30709_ = (0.000000000001f >= _e8631_);
                                            }
                                            let _e8646_ = phi_30709_;
                                            let _e8647_ = select(_e8631_, 0.000000000001f, _e8646_);
                                            if (_e8632_ != _e8632_) {
                                                phi_30724_ = true;
                                            } else {
                                                phi_30724_ = (0.000000000001f >= _e8632_);
                                            }
                                            let _e8651_ = phi_30724_;
                                            let _e8652_ = select(_e8632_, 0.000000000001f, _e8651_);
                                            if (_e8633_ != _e8633_) {
                                                phi_30739_ = true;
                                            } else {
                                                phi_30739_ = (0.000000000001f >= _e8633_);
                                            }
                                            let _e8656_ = phi_30739_;
                                            let _e8657_ = select(_e8633_, 0.000000000001f, _e8656_);
                                            let _e8658_ = (_e8642_ * 0.5f);
                                            let _e8659_ = (_e8647_ * 0.5f);
                                            let _e8660_ = (_e8652_ * 0.5f);
                                            let _e8661_ = (_e8657_ * 0.5f);
                                            let _e8666_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e8642_) >> bitcast<u32>(1i))));
                                            let _e8671_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e8647_) >> bitcast<u32>(1i))));
                                            let _e8676_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e8652_) >> bitcast<u32>(1i))));
                                            let _e8681_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e8657_) >> bitcast<u32>(1i))));
                                            let _e8694_ = (_e8666_ * (1.5f - (_e8658_ * (_e8666_ * _e8666_))));
                                            let _e8695_ = (_e8671_ * (1.5f - (_e8659_ * (_e8671_ * _e8671_))));
                                            let _e8696_ = (_e8676_ * (1.5f - (_e8660_ * (_e8676_ * _e8676_))));
                                            let _e8697_ = (_e8681_ * (1.5f - (_e8661_ * (_e8681_ * _e8681_))));
                                            let _e8710_ = (_e8694_ * (1.5f - (_e8658_ * (_e8694_ * _e8694_))));
                                            let _e8711_ = (_e8695_ * (1.5f - (_e8659_ * (_e8695_ * _e8695_))));
                                            let _e8712_ = (_e8696_ * (1.5f - (_e8660_ * (_e8696_ * _e8696_))));
                                            let _e8713_ = (_e8697_ * (1.5f - (_e8661_ * (_e8697_ * _e8697_))));
                                            let _e8726_ = (_e8710_ * (1.5f - (_e8658_ * (_e8710_ * _e8710_))));
                                            let _e8727_ = (_e8711_ * (1.5f - (_e8659_ * (_e8711_ * _e8711_))));
                                            let _e8728_ = (_e8712_ * (1.5f - (_e8660_ * (_e8712_ * _e8712_))));
                                            let _e8729_ = (_e8713_ * (1.5f - (_e8661_ * (_e8713_ * _e8713_))));
                                            if (_e8634_ != _e8634_) {
                                                phi_30754_ = true;
                                            } else {
                                                phi_30754_ = (0.000000000001f >= _e8634_);
                                            }
                                            let _e8733_ = phi_30754_;
                                            let _e8734_ = select(_e8634_, 0.000000000001f, _e8733_);
                                            if (_e8635_ != _e8635_) {
                                                phi_30769_ = true;
                                            } else {
                                                phi_30769_ = (0.000000000001f >= _e8635_);
                                            }
                                            let _e8738_ = phi_30769_;
                                            let _e8739_ = select(_e8635_, 0.000000000001f, _e8738_);
                                            if (_e8636_ != _e8636_) {
                                                phi_30784_ = true;
                                            } else {
                                                phi_30784_ = (0.000000000001f >= _e8636_);
                                            }
                                            let _e8743_ = phi_30784_;
                                            let _e8744_ = select(_e8636_, 0.000000000001f, _e8743_);
                                            if (_e8637_ != _e8637_) {
                                                phi_30799_ = true;
                                            } else {
                                                phi_30799_ = (0.000000000001f >= _e8637_);
                                            }
                                            let _e8748_ = phi_30799_;
                                            let _e8749_ = select(_e8637_, 0.000000000001f, _e8748_);
                                            let _e8750_ = (_e8734_ * 0.5f);
                                            let _e8751_ = (_e8739_ * 0.5f);
                                            let _e8752_ = (_e8744_ * 0.5f);
                                            let _e8753_ = (_e8749_ * 0.5f);
                                            let _e8758_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e8734_) >> bitcast<u32>(1i))));
                                            let _e8763_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e8739_) >> bitcast<u32>(1i))));
                                            let _e8768_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e8744_) >> bitcast<u32>(1i))));
                                            let _e8773_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e8749_) >> bitcast<u32>(1i))));
                                            let _e8786_ = (_e8758_ * (1.5f - (_e8750_ * (_e8758_ * _e8758_))));
                                            let _e8787_ = (_e8763_ * (1.5f - (_e8751_ * (_e8763_ * _e8763_))));
                                            let _e8788_ = (_e8768_ * (1.5f - (_e8752_ * (_e8768_ * _e8768_))));
                                            let _e8789_ = (_e8773_ * (1.5f - (_e8753_ * (_e8773_ * _e8773_))));
                                            let _e8802_ = (_e8786_ * (1.5f - (_e8750_ * (_e8786_ * _e8786_))));
                                            let _e8803_ = (_e8787_ * (1.5f - (_e8751_ * (_e8787_ * _e8787_))));
                                            let _e8804_ = (_e8788_ * (1.5f - (_e8752_ * (_e8788_ * _e8788_))));
                                            let _e8805_ = (_e8789_ * (1.5f - (_e8753_ * (_e8789_ * _e8789_))));
                                            let _e8818_ = (_e8802_ * (1.5f - (_e8750_ * (_e8802_ * _e8802_))));
                                            let _e8819_ = (_e8803_ * (1.5f - (_e8751_ * (_e8803_ * _e8803_))));
                                            let _e8820_ = (_e8804_ * (1.5f - (_e8752_ * (_e8804_ * _e8804_))));
                                            let _e8821_ = (_e8805_ * (1.5f - (_e8753_ * (_e8805_ * _e8805_))));
                                            let _e8822_ = (_e8630_ * _e8726_);
                                            let _e8823_ = (_e8631_ * _e8727_);
                                            let _e8824_ = (_e8632_ * _e8728_);
                                            let _e8825_ = (_e8633_ * _e8729_);
                                            let _e8826_ = (_e8634_ * _e8818_);
                                            let _e8827_ = (_e8635_ * _e8819_);
                                            let _e8828_ = (_e8636_ * _e8820_);
                                            let _e8829_ = (_e8637_ * _e8821_);
                                            let _e8830_ = (_e8822_ + 1f);
                                            let _e8831_ = (_e8823_ + 1f);
                                            let _e8832_ = (_e8824_ + 1f);
                                            let _e8833_ = (_e8825_ + 1f);
                                            let _e8836_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8830_)));
                                            let _e8839_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8831_)));
                                            let _e8842_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8832_)));
                                            let _e8845_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8833_)));
                                            let _e8855_ = (_e8836_ + (_e8836_ * (1f - (_e8830_ * _e8836_))));
                                            let _e8857_ = (_e8839_ + (_e8839_ * (1f - (_e8831_ * _e8839_))));
                                            let _e8859_ = (_e8842_ + (_e8842_ * (1f - (_e8832_ * _e8842_))));
                                            let _e8861_ = (_e8845_ + (_e8845_ * (1f - (_e8833_ * _e8845_))));
                                            let _e8871_ = (_e8855_ + (_e8855_ * (1f - (_e8830_ * _e8855_))));
                                            let _e8873_ = (_e8857_ + (_e8857_ * (1f - (_e8831_ * _e8857_))));
                                            let _e8875_ = (_e8859_ + (_e8859_ * (1f - (_e8832_ * _e8859_))));
                                            let _e8877_ = (_e8861_ + (_e8861_ * (1f - (_e8833_ * _e8861_))));
                                            let _e8894_ = (_e8622_ * (_e8871_ + (_e8871_ * (1f - (_e8830_ * _e8871_)))));
                                            let _e8895_ = (_e8623_ * (_e8873_ + (_e8873_ * (1f - (_e8831_ * _e8873_)))));
                                            let _e8896_ = (_e8624_ * (_e8875_ + (_e8875_ * (1f - (_e8832_ * _e8875_)))));
                                            let _e8897_ = (_e8625_ * (_e8877_ + (_e8877_ * (1f - (_e8833_ * _e8877_)))));
                                            let _e8898_ = (_e8826_ + 1f);
                                            let _e8899_ = (_e8827_ + 1f);
                                            let _e8900_ = (_e8828_ + 1f);
                                            let _e8901_ = (_e8829_ + 1f);
                                            let _e8904_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8898_)));
                                            let _e8907_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8899_)));
                                            let _e8910_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8900_)));
                                            let _e8913_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8901_)));
                                            let _e8923_ = (_e8904_ + (_e8904_ * (1f - (_e8898_ * _e8904_))));
                                            let _e8925_ = (_e8907_ + (_e8907_ * (1f - (_e8899_ * _e8907_))));
                                            let _e8927_ = (_e8910_ + (_e8910_ * (1f - (_e8900_ * _e8910_))));
                                            let _e8929_ = (_e8913_ + (_e8913_ * (1f - (_e8901_ * _e8913_))));
                                            let _e8939_ = (_e8923_ + (_e8923_ * (1f - (_e8898_ * _e8923_))));
                                            let _e8941_ = (_e8925_ + (_e8925_ * (1f - (_e8899_ * _e8925_))));
                                            let _e8943_ = (_e8927_ + (_e8927_ * (1f - (_e8900_ * _e8927_))));
                                            let _e8945_ = (_e8929_ + (_e8929_ * (1f - (_e8901_ * _e8929_))));
                                            let _e8962_ = (_e8626_ * (_e8939_ + (_e8939_ * (1f - (_e8898_ * _e8939_)))));
                                            let _e8963_ = (_e8627_ * (_e8941_ + (_e8941_ * (1f - (_e8899_ * _e8941_)))));
                                            let _e8964_ = (_e8628_ * (_e8943_ + (_e8943_ * (1f - (_e8900_ * _e8943_)))));
                                            let _e8965_ = (_e8629_ * (_e8945_ + (_e8945_ * (1f - (_e8901_ * _e8945_)))));
                                            let _e8966_ = (_e8822_ + _e8826_);
                                            let _e8967_ = (_e8823_ + _e8827_);
                                            let _e8968_ = (_e8824_ + _e8828_);
                                            let _e8969_ = (_e8825_ + _e8829_);
                                            let _e8972_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8966_)));
                                            let _e8975_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8967_)));
                                            let _e8978_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8968_)));
                                            let _e8981_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8969_)));
                                            let _e8991_ = (_e8972_ + (_e8972_ * (1f - (_e8966_ * _e8972_))));
                                            let _e8993_ = (_e8975_ + (_e8975_ * (1f - (_e8967_ * _e8975_))));
                                            let _e8995_ = (_e8978_ + (_e8978_ * (1f - (_e8968_ * _e8978_))));
                                            let _e8997_ = (_e8981_ + (_e8981_ * (1f - (_e8969_ * _e8981_))));
                                            let _e9007_ = (_e8991_ + (_e8991_ * (1f - (_e8966_ * _e8991_))));
                                            let _e9009_ = (_e8993_ + (_e8993_ * (1f - (_e8967_ * _e8993_))));
                                            let _e9011_ = (_e8995_ + (_e8995_ * (1f - (_e8968_ * _e8995_))));
                                            let _e9013_ = (_e8997_ + (_e8997_ * (1f - (_e8969_ * _e8997_))));
                                            let _e9023_ = (_e9007_ + (_e9007_ * (1f - (_e8966_ * _e9007_))));
                                            let _e9025_ = (_e9009_ + (_e9009_ * (1f - (_e8967_ * _e9009_))));
                                            let _e9027_ = (_e9011_ + (_e9011_ * (1f - (_e8968_ * _e9011_))));
                                            let _e9029_ = (_e9013_ + (_e9013_ * (1f - (_e8969_ * _e9013_))));
                                            let _e9050_ = (((_e8605_ + _e8537_) * _e9023_) * (1f + (0.5f * (_e8726_ * _e8818_))));
                                            let _e9051_ = (((_e8610_ + _e8542_) * _e9025_) * (1f + (0.5f * (_e8727_ * _e8819_))));
                                            let _e9052_ = (((_e8615_ + _e8547_) * _e9027_) * (1f + (0.5f * (_e8728_ * _e8820_))));
                                            let _e9053_ = (((_e8620_ + _e8552_) * _e9029_) * (1f + (0.5f * (_e8729_ * _e8821_))));
                                            let _e9054_ = (_e8894_ + _e8962_);
                                            let _e9055_ = (_e8895_ + _e8963_);
                                            let _e9056_ = (_e8896_ + _e8964_);
                                            let _e9057_ = (_e8897_ + _e8965_);
                                            let _e9098_ = ((((((_e9054_ * (2f + _e9054_)) + ((_e8894_ * _e8962_) * (1f + _e9054_))) + (_e8605_ * _e8537_)) * _e9023_) * _e8726_) * _e8818_);
                                            let _e9099_ = ((((((_e9055_ * (2f + _e9055_)) + ((_e8895_ * _e8963_) * (1f + _e9055_))) + (_e8610_ * _e8542_)) * _e9025_) * _e8727_) * _e8819_);
                                            let _e9100_ = ((((((_e9056_ * (2f + _e9056_)) + ((_e8896_ * _e8964_) * (1f + _e9056_))) + (_e8615_ * _e8547_)) * _e9027_) * _e8728_) * _e8820_);
                                            let _e9101_ = ((((((_e9057_ * (2f + _e9057_)) + ((_e8897_ * _e8965_) * (1f + _e9057_))) + (_e8620_ * _e8552_)) * _e9029_) * _e8729_) * _e8821_);
                                            let _e9104_ = bitcast<f32>((bitcast<u32>(_e8537_) & 2147483647u));
                                            let _e9107_ = bitcast<f32>((bitcast<u32>(_e8542_) & 2147483647u));
                                            let _e9110_ = bitcast<f32>((bitcast<u32>(_e8547_) & 2147483647u));
                                            let _e9113_ = bitcast<f32>((bitcast<u32>(_e8552_) & 2147483647u));
                                            let _e9116_ = bitcast<f32>((bitcast<u32>(_e8605_) & 2147483647u));
                                            let _e9119_ = bitcast<f32>((bitcast<u32>(_e8610_) & 2147483647u));
                                            let _e9122_ = bitcast<f32>((bitcast<u32>(_e8615_) & 2147483647u));
                                            let _e9125_ = bitcast<f32>((bitcast<u32>(_e8620_) & 2147483647u));
                                            if (_e9104_ != _e9104_) {
                                                phi_30814_ = true;
                                            } else {
                                                phi_30814_ = (_e9116_ >= _e9104_);
                                            }
                                            let _e9129_ = phi_30814_;
                                            if (_e9107_ != _e9107_) {
                                                phi_30829_ = true;
                                            } else {
                                                phi_30829_ = (_e9119_ >= _e9107_);
                                            }
                                            let _e9134_ = phi_30829_;
                                            if (_e9110_ != _e9110_) {
                                                phi_30844_ = true;
                                            } else {
                                                phi_30844_ = (_e9122_ >= _e9110_);
                                            }
                                            let _e9139_ = phi_30844_;
                                            if (_e9113_ != _e9113_) {
                                                phi_30859_ = true;
                                            } else {
                                                phi_30859_ = (_e9125_ >= _e9113_);
                                            }
                                            let _e9144_ = phi_30859_;
                                            if (_e9050_ != _e9050_) {
                                                phi_30874_ = true;
                                            } else {
                                                phi_30874_ = (-1f >= _e9050_);
                                            }
                                            let _e9149_ = phi_30874_;
                                            let _e9150_ = select(_e9050_, -1f, _e9149_);
                                            if (_e9051_ != _e9051_) {
                                                phi_30889_ = true;
                                            } else {
                                                phi_30889_ = (-1f >= _e9051_);
                                            }
                                            let _e9154_ = phi_30889_;
                                            let _e9155_ = select(_e9051_, -1f, _e9154_);
                                            if (_e9052_ != _e9052_) {
                                                phi_30904_ = true;
                                            } else {
                                                phi_30904_ = (-1f >= _e9052_);
                                            }
                                            let _e9159_ = phi_30904_;
                                            let _e9160_ = select(_e9052_, -1f, _e9159_);
                                            if (_e9053_ != _e9053_) {
                                                phi_30919_ = true;
                                            } else {
                                                phi_30919_ = (-1f >= _e9053_);
                                            }
                                            let _e9164_ = phi_30919_;
                                            let _e9165_ = select(_e9053_, -1f, _e9164_);
                                            if (_e9150_ != _e9150_) {
                                                phi_30934_ = true;
                                            } else {
                                                phi_30934_ = (1f <= _e9150_);
                                            }
                                            let _e9169_ = phi_30934_;
                                            if (_e9155_ != _e9155_) {
                                                phi_30949_ = true;
                                            } else {
                                                phi_30949_ = (1f <= _e9155_);
                                            }
                                            let _e9174_ = phi_30949_;
                                            if (_e9160_ != _e9160_) {
                                                phi_30964_ = true;
                                            } else {
                                                phi_30964_ = (1f <= _e9160_);
                                            }
                                            let _e9179_ = phi_30964_;
                                            if (_e9165_ != _e9165_) {
                                                phi_30979_ = true;
                                            } else {
                                                phi_30979_ = (1f <= _e9165_);
                                            }
                                            let _e9184_ = phi_30979_;
                                            let _e9186_ = (select(_e9104_, _e9116_, _e9129_) <= 0f);
                                            let _e9187_ = select(select(_e9150_, 1f, _e9169_), 0f, _e9186_);
                                            let _e9188_ = (select(_e9107_, _e9119_, _e9134_) <= 0f);
                                            let _e9189_ = select(select(_e9155_, 1f, _e9174_), 0f, _e9188_);
                                            let _e9190_ = (select(_e9110_, _e9122_, _e9139_) <= 0f);
                                            let _e9191_ = select(select(_e9160_, 1f, _e9179_), 0f, _e9190_);
                                            let _e9192_ = (select(_e9113_, _e9125_, _e9144_) <= 0f);
                                            let _e9193_ = select(select(_e9165_, 1f, _e9184_), 0f, _e9192_);
                                            if (_e9098_ != _e9098_) {
                                                phi_30994_ = true;
                                            } else {
                                                phi_30994_ = (0f >= _e9098_);
                                            }
                                            let _e9198_ = phi_30994_;
                                            let _e9199_ = select(_e9098_, 0f, _e9198_);
                                            if (_e9099_ != _e9099_) {
                                                phi_31009_ = true;
                                            } else {
                                                phi_31009_ = (0f >= _e9099_);
                                            }
                                            let _e9203_ = phi_31009_;
                                            let _e9204_ = select(_e9099_, 0f, _e9203_);
                                            if (_e9100_ != _e9100_) {
                                                phi_31024_ = true;
                                            } else {
                                                phi_31024_ = (0f >= _e9100_);
                                            }
                                            let _e9208_ = phi_31024_;
                                            let _e9209_ = select(_e9100_, 0f, _e9208_);
                                            if (_e9101_ != _e9101_) {
                                                phi_31039_ = true;
                                            } else {
                                                phi_31039_ = (0f >= _e9101_);
                                            }
                                            let _e9213_ = phi_31039_;
                                            let _e9214_ = select(_e9101_, 0f, _e9213_);
                                            if (_e9199_ != _e9199_) {
                                                phi_31054_ = true;
                                            } else {
                                                phi_31054_ = (1f <= _e9199_);
                                            }
                                            let _e9218_ = phi_31054_;
                                            if (_e9204_ != _e9204_) {
                                                phi_31069_ = true;
                                            } else {
                                                phi_31069_ = (1f <= _e9204_);
                                            }
                                            let _e9223_ = phi_31069_;
                                            if (_e9209_ != _e9209_) {
                                                phi_31084_ = true;
                                            } else {
                                                phi_31084_ = (1f <= _e9209_);
                                            }
                                            let _e9228_ = phi_31084_;
                                            if (_e9214_ != _e9214_) {
                                                phi_31099_ = true;
                                            } else {
                                                phi_31099_ = (1f <= _e9214_);
                                            }
                                            let _e9233_ = phi_31099_;
                                            let _e9239_ = array<f32, 4>(select(select(_e9199_, 1f, _e9218_), 0f, _e9186_), select(select(_e9204_, 1f, _e9223_), 0f, _e9188_), select(select(_e9209_, 1f, _e9228_), 0f, _e9190_), select(select(_e9214_, 1f, _e9233_), 0f, _e9192_));
                                            if (_e8477_ <= 0f) {
                                                if (_e8482_ <= 0f) {
                                                    let _e9242_ = (_e8487_ <= 0f);
                                                    if _e9242_ {
                                                        phi_20904_ = (_e8492_ <= 0f);
                                                    } else {
                                                        phi_20904_ = bool();
                                                    }
                                                    let _e9245_ = phi_20904_;
                                                    phi_20906_ = _e9245_;
                                                    phi_20907_ = select(true, false, _e9242_);
                                                } else {
                                                    phi_20906_ = bool();
                                                    phi_20907_ = true;
                                                }
                                                let _e9248_ = phi_20906_;
                                                let _e9250_ = phi_20907_;
                                                phi_20908_ = _e9248_;
                                                phi_20909_ = _e9250_;
                                            } else {
                                                phi_20908_ = bool();
                                                phi_20909_ = true;
                                            }
                                            let _e9252_ = phi_20908_;
                                            let _e9254_ = phi_20909_;
                                            if select(_e9252_, false, _e9254_) {
                                                phi_21597_ = type_33_(type_32_(array<f32, 4>(_e9187_, _e9189_, _e9191_, _e9193_)), type_32_(_e9239_), type_32_(_e8621_));
                                            } else {
                                                if _e8513_ {
                                                    phi_31114_ = true;
                                                } else {
                                                    phi_31114_ = (-4096f >= _e8506_);
                                                }
                                                let _e9258_ = phi_31114_;
                                                let _e9259_ = select(_e8506_, -4096f, _e9258_);
                                                if _e8518_ {
                                                    phi_31129_ = true;
                                                } else {
                                                    phi_31129_ = (-4096f >= _e8508_);
                                                }
                                                let _e9262_ = phi_31129_;
                                                let _e9263_ = select(_e8508_, -4096f, _e9262_);
                                                if _e8523_ {
                                                    phi_31144_ = true;
                                                } else {
                                                    phi_31144_ = (-4096f >= _e8510_);
                                                }
                                                let _e9266_ = phi_31144_;
                                                let _e9267_ = select(_e8510_, -4096f, _e9266_);
                                                if _e8528_ {
                                                    phi_31159_ = true;
                                                } else {
                                                    phi_31159_ = (-4096f >= _e8512_);
                                                }
                                                let _e9270_ = phi_31159_;
                                                let _e9271_ = select(_e8512_, -4096f, _e9270_);
                                                if (_e9259_ != _e9259_) {
                                                    phi_31174_ = true;
                                                } else {
                                                    phi_31174_ = (4096f <= _e9259_);
                                                }
                                                let _e9275_ = phi_31174_;
                                                let _e9276_ = select(_e9259_, 4096f, _e9275_);
                                                if (_e9263_ != _e9263_) {
                                                    phi_31189_ = true;
                                                } else {
                                                    phi_31189_ = (4096f <= _e9263_);
                                                }
                                                let _e9280_ = phi_31189_;
                                                let _e9281_ = select(_e9263_, 4096f, _e9280_);
                                                if (_e9267_ != _e9267_) {
                                                    phi_31204_ = true;
                                                } else {
                                                    phi_31204_ = (4096f <= _e9267_);
                                                }
                                                let _e9285_ = phi_31204_;
                                                let _e9286_ = select(_e9267_, 4096f, _e9285_);
                                                if (_e9271_ != _e9271_) {
                                                    phi_31219_ = true;
                                                } else {
                                                    phi_31219_ = (4096f <= _e9271_);
                                                }
                                                let _e9290_ = phi_31219_;
                                                let _e9291_ = select(_e9271_, 4096f, _e9290_);
                                                let _e9305_ = select(0f, _e9276_, (bitcast<f32>((bitcast<u32>(_e9276_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                let _e9307_ = select(0f, _e9281_, (bitcast<f32>((bitcast<u32>(_e9281_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                let _e9309_ = select(0f, _e9286_, (bitcast<f32>((bitcast<u32>(_e9286_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                let _e9311_ = select(0f, _e9291_, (bitcast<f32>((bitcast<u32>(_e9291_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                if (_e9305_ != _e9305_) {
                                                    phi_31234_ = true;
                                                } else {
                                                    phi_31234_ = (-1000000000000000000f >= _e9305_);
                                                }
                                                let _e9315_ = phi_31234_;
                                                let _e9316_ = select(_e9305_, -1000000000000000000f, _e9315_);
                                                if (_e9307_ != _e9307_) {
                                                    phi_31249_ = true;
                                                } else {
                                                    phi_31249_ = (-1000000000000000000f >= _e9307_);
                                                }
                                                let _e9320_ = phi_31249_;
                                                let _e9321_ = select(_e9307_, -1000000000000000000f, _e9320_);
                                                if (_e9309_ != _e9309_) {
                                                    phi_31264_ = true;
                                                } else {
                                                    phi_31264_ = (-1000000000000000000f >= _e9309_);
                                                }
                                                let _e9325_ = phi_31264_;
                                                let _e9326_ = select(_e9309_, -1000000000000000000f, _e9325_);
                                                if (_e9311_ != _e9311_) {
                                                    phi_31279_ = true;
                                                } else {
                                                    phi_31279_ = (-1000000000000000000f >= _e9311_);
                                                }
                                                let _e9330_ = phi_31279_;
                                                let _e9331_ = select(_e9311_, -1000000000000000000f, _e9330_);
                                                if (_e9316_ != _e9316_) {
                                                    phi_31294_ = true;
                                                } else {
                                                    phi_31294_ = (1000000000000000000f <= _e9316_);
                                                }
                                                let _e9335_ = phi_31294_;
                                                let _e9336_ = select(_e9316_, 1000000000000000000f, _e9335_);
                                                if (_e9321_ != _e9321_) {
                                                    phi_31309_ = true;
                                                } else {
                                                    phi_31309_ = (1000000000000000000f <= _e9321_);
                                                }
                                                let _e9340_ = phi_31309_;
                                                let _e9341_ = select(_e9321_, 1000000000000000000f, _e9340_);
                                                if (_e9326_ != _e9326_) {
                                                    phi_31324_ = true;
                                                } else {
                                                    phi_31324_ = (1000000000000000000f <= _e9326_);
                                                }
                                                let _e9345_ = phi_31324_;
                                                let _e9346_ = select(_e9326_, 1000000000000000000f, _e9345_);
                                                if (_e9331_ != _e9331_) {
                                                    phi_31339_ = true;
                                                } else {
                                                    phi_31339_ = (1000000000000000000f <= _e9331_);
                                                }
                                                let _e9350_ = phi_31339_;
                                                let _e9351_ = select(_e9331_, 1000000000000000000f, _e9350_);
                                                let _e9353_ = select(0f, _e8605_, (_e9116_ <= 340282350000000000000000000000000000000f));
                                                let _e9355_ = select(0f, _e8610_, (_e9119_ <= 340282350000000000000000000000000000000f));
                                                let _e9357_ = select(0f, _e8615_, (_e9122_ <= 340282350000000000000000000000000000000f));
                                                let _e9359_ = select(0f, _e8620_, (_e9125_ <= 340282350000000000000000000000000000000f));
                                                if (_e9353_ != _e9353_) {
                                                    phi_31354_ = true;
                                                } else {
                                                    phi_31354_ = (-1000000000000000000f >= _e9353_);
                                                }
                                                let _e9363_ = phi_31354_;
                                                let _e9364_ = select(_e9353_, -1000000000000000000f, _e9363_);
                                                if (_e9355_ != _e9355_) {
                                                    phi_31369_ = true;
                                                } else {
                                                    phi_31369_ = (-1000000000000000000f >= _e9355_);
                                                }
                                                let _e9368_ = phi_31369_;
                                                let _e9369_ = select(_e9355_, -1000000000000000000f, _e9368_);
                                                if (_e9357_ != _e9357_) {
                                                    phi_31384_ = true;
                                                } else {
                                                    phi_31384_ = (-1000000000000000000f >= _e9357_);
                                                }
                                                let _e9373_ = phi_31384_;
                                                let _e9374_ = select(_e9357_, -1000000000000000000f, _e9373_);
                                                if (_e9359_ != _e9359_) {
                                                    phi_31399_ = true;
                                                } else {
                                                    phi_31399_ = (-1000000000000000000f >= _e9359_);
                                                }
                                                let _e9378_ = phi_31399_;
                                                let _e9379_ = select(_e9359_, -1000000000000000000f, _e9378_);
                                                if (_e9364_ != _e9364_) {
                                                    phi_31414_ = true;
                                                } else {
                                                    phi_31414_ = (1000000000000000000f <= _e9364_);
                                                }
                                                let _e9383_ = phi_31414_;
                                                let _e9384_ = select(_e9364_, 1000000000000000000f, _e9383_);
                                                if (_e9369_ != _e9369_) {
                                                    phi_31429_ = true;
                                                } else {
                                                    phi_31429_ = (1000000000000000000f <= _e9369_);
                                                }
                                                let _e9388_ = phi_31429_;
                                                let _e9389_ = select(_e9369_, 1000000000000000000f, _e9388_);
                                                if (_e9374_ != _e9374_) {
                                                    phi_31444_ = true;
                                                } else {
                                                    phi_31444_ = (1000000000000000000f <= _e9374_);
                                                }
                                                let _e9393_ = phi_31444_;
                                                let _e9394_ = select(_e9374_, 1000000000000000000f, _e9393_);
                                                if (_e9379_ != _e9379_) {
                                                    phi_31459_ = true;
                                                } else {
                                                    phi_31459_ = (1000000000000000000f <= _e9379_);
                                                }
                                                let _e9398_ = phi_31459_;
                                                let _e9399_ = select(_e9379_, 1000000000000000000f, _e9398_);
                                                let _e9400_ = (_e9336_ != _e9336_);
                                                if _e9400_ {
                                                    phi_31474_ = true;
                                                } else {
                                                    phi_31474_ = (_e9384_ <= _e9336_);
                                                }
                                                let _e9403_ = phi_31474_;
                                                let _e9404_ = select(_e9336_, _e9384_, _e9403_);
                                                let _e9405_ = (_e9341_ != _e9341_);
                                                if _e9405_ {
                                                    phi_31489_ = true;
                                                } else {
                                                    phi_31489_ = (_e9389_ <= _e9341_);
                                                }
                                                let _e9408_ = phi_31489_;
                                                let _e9409_ = select(_e9341_, _e9389_, _e9408_);
                                                let _e9410_ = (_e9346_ != _e9346_);
                                                if _e9410_ {
                                                    phi_31504_ = true;
                                                } else {
                                                    phi_31504_ = (_e9394_ <= _e9346_);
                                                }
                                                let _e9413_ = phi_31504_;
                                                let _e9414_ = select(_e9346_, _e9394_, _e9413_);
                                                let _e9415_ = (_e9351_ != _e9351_);
                                                if _e9415_ {
                                                    phi_31519_ = true;
                                                } else {
                                                    phi_31519_ = (_e9399_ <= _e9351_);
                                                }
                                                let _e9418_ = phi_31519_;
                                                let _e9419_ = select(_e9351_, _e9399_, _e9418_);
                                                if _e9400_ {
                                                    phi_31534_ = true;
                                                } else {
                                                    phi_31534_ = (_e9384_ >= _e9336_);
                                                }
                                                let _e9422_ = phi_31534_;
                                                let _e9423_ = select(_e9336_, _e9384_, _e9422_);
                                                if _e9405_ {
                                                    phi_31549_ = true;
                                                } else {
                                                    phi_31549_ = (_e9389_ >= _e9341_);
                                                }
                                                let _e9426_ = phi_31549_;
                                                let _e9427_ = select(_e9341_, _e9389_, _e9426_);
                                                if _e9410_ {
                                                    phi_31564_ = true;
                                                } else {
                                                    phi_31564_ = (_e9394_ >= _e9346_);
                                                }
                                                let _e9430_ = phi_31564_;
                                                let _e9431_ = select(_e9346_, _e9394_, _e9430_);
                                                if _e9415_ {
                                                    phi_31579_ = true;
                                                } else {
                                                    phi_31579_ = (_e9399_ >= _e9351_);
                                                }
                                                let _e9434_ = phi_31579_;
                                                let _e9435_ = select(_e9351_, _e9399_, _e9434_);
                                                if (_e9404_ != _e9404_) {
                                                    phi_31594_ = true;
                                                } else {
                                                    phi_31594_ = (-1f >= _e9404_);
                                                }
                                                let _e9439_ = phi_31594_;
                                                let _e9440_ = select(_e9404_, -1f, _e9439_);
                                                if (_e9409_ != _e9409_) {
                                                    phi_31609_ = true;
                                                } else {
                                                    phi_31609_ = (-1f >= _e9409_);
                                                }
                                                let _e9444_ = phi_31609_;
                                                let _e9445_ = select(_e9409_, -1f, _e9444_);
                                                if (_e9414_ != _e9414_) {
                                                    phi_31624_ = true;
                                                } else {
                                                    phi_31624_ = (-1f >= _e9414_);
                                                }
                                                let _e9449_ = phi_31624_;
                                                let _e9450_ = select(_e9414_, -1f, _e9449_);
                                                if (_e9419_ != _e9419_) {
                                                    phi_31639_ = true;
                                                } else {
                                                    phi_31639_ = (-1f >= _e9419_);
                                                }
                                                let _e9454_ = phi_31639_;
                                                let _e9455_ = select(_e9419_, -1f, _e9454_);
                                                if (_e9440_ != _e9440_) {
                                                    phi_31654_ = true;
                                                } else {
                                                    phi_31654_ = (1f <= _e9440_);
                                                }
                                                let _e9459_ = phi_31654_;
                                                let _e9460_ = select(_e9440_, 1f, _e9459_);
                                                if (_e9445_ != _e9445_) {
                                                    phi_31669_ = true;
                                                } else {
                                                    phi_31669_ = (1f <= _e9445_);
                                                }
                                                let _e9464_ = phi_31669_;
                                                let _e9465_ = select(_e9445_, 1f, _e9464_);
                                                if (_e9450_ != _e9450_) {
                                                    phi_31684_ = true;
                                                } else {
                                                    phi_31684_ = (1f <= _e9450_);
                                                }
                                                let _e9469_ = phi_31684_;
                                                let _e9470_ = select(_e9450_, 1f, _e9469_);
                                                if (_e9455_ != _e9455_) {
                                                    phi_31699_ = true;
                                                } else {
                                                    phi_31699_ = (1f <= _e9455_);
                                                }
                                                let _e9474_ = phi_31699_;
                                                let _e9475_ = select(_e9455_, 1f, _e9474_);
                                                if (_e9423_ != _e9423_) {
                                                    phi_31714_ = true;
                                                } else {
                                                    phi_31714_ = (-1f >= _e9423_);
                                                }
                                                let _e9479_ = phi_31714_;
                                                let _e9480_ = select(_e9423_, -1f, _e9479_);
                                                if (_e9427_ != _e9427_) {
                                                    phi_31729_ = true;
                                                } else {
                                                    phi_31729_ = (-1f >= _e9427_);
                                                }
                                                let _e9484_ = phi_31729_;
                                                let _e9485_ = select(_e9427_, -1f, _e9484_);
                                                if (_e9431_ != _e9431_) {
                                                    phi_31744_ = true;
                                                } else {
                                                    phi_31744_ = (-1f >= _e9431_);
                                                }
                                                let _e9489_ = phi_31744_;
                                                let _e9490_ = select(_e9431_, -1f, _e9489_);
                                                if (_e9435_ != _e9435_) {
                                                    phi_31759_ = true;
                                                } else {
                                                    phi_31759_ = (-1f >= _e9435_);
                                                }
                                                let _e9494_ = phi_31759_;
                                                let _e9495_ = select(_e9435_, -1f, _e9494_);
                                                if (_e9480_ != _e9480_) {
                                                    phi_31774_ = true;
                                                } else {
                                                    phi_31774_ = (1f <= _e9480_);
                                                }
                                                let _e9499_ = phi_31774_;
                                                let _e9500_ = select(_e9480_, 1f, _e9499_);
                                                if (_e9485_ != _e9485_) {
                                                    phi_31789_ = true;
                                                } else {
                                                    phi_31789_ = (1f <= _e9485_);
                                                }
                                                let _e9504_ = phi_31789_;
                                                let _e9505_ = select(_e9485_, 1f, _e9504_);
                                                if (_e9490_ != _e9490_) {
                                                    phi_31804_ = true;
                                                } else {
                                                    phi_31804_ = (1f <= _e9490_);
                                                }
                                                let _e9509_ = phi_31804_;
                                                let _e9510_ = select(_e9490_, 1f, _e9509_);
                                                if (_e9495_ != _e9495_) {
                                                    phi_31819_ = true;
                                                } else {
                                                    phi_31819_ = (1f <= _e9495_);
                                                }
                                                let _e9514_ = phi_31819_;
                                                let _e9515_ = select(_e9495_, 1f, _e9514_);
                                                let _e9520_ = (0.5f * (_e9500_ + _e9460_));
                                                let _e9521_ = (0.5f * (_e9505_ + _e9465_));
                                                let _e9522_ = (0.5f * (_e9510_ + _e9470_));
                                                let _e9523_ = (0.5f * (_e9515_ + _e9475_));
                                                let _e9524_ = (_e9500_ - _e9460_);
                                                let _e9525_ = (_e9505_ - _e9465_);
                                                let _e9526_ = (_e9510_ - _e9470_);
                                                let _e9527_ = (_e9515_ - _e9475_);
                                                let _e9528_ = (0.5f * _e9524_);
                                                let _e9529_ = (0.5f * _e9525_);
                                                let _e9530_ = (0.5f * _e9526_);
                                                let _e9531_ = (0.5f * _e9527_);
                                                let _e9532_ = (_e9520_ * _e9520_);
                                                let _e9533_ = (_e9521_ * _e9521_);
                                                let _e9534_ = (_e9522_ * _e9522_);
                                                let _e9535_ = (_e9523_ * _e9523_);
                                                let _e9536_ = (_e9528_ * _e9528_);
                                                let _e9537_ = (_e9529_ * _e9529_);
                                                let _e9538_ = (_e9530_ * _e9530_);
                                                let _e9539_ = (_e9531_ * _e9531_);
                                                if (_e9524_ != _e9524_) {
                                                    phi_31834_ = true;
                                                } else {
                                                    phi_31834_ = (0f >= _e9524_);
                                                }
                                                let _e9543_ = phi_31834_;
                                                if (_e9525_ != _e9525_) {
                                                    phi_31849_ = true;
                                                } else {
                                                    phi_31849_ = (0f >= _e9525_);
                                                }
                                                let _e9548_ = phi_31849_;
                                                if (_e9526_ != _e9526_) {
                                                    phi_31864_ = true;
                                                } else {
                                                    phi_31864_ = (0f >= _e9526_);
                                                }
                                                let _e9553_ = phi_31864_;
                                                if (_e9527_ != _e9527_) {
                                                    phi_31879_ = true;
                                                } else {
                                                    phi_31879_ = (0f >= _e9527_);
                                                }
                                                let _e9558_ = phi_31879_;
                                                let _e9560_ = (_e9423_ - _e9404_);
                                                let _e9561_ = (_e9427_ - _e9409_);
                                                let _e9562_ = (_e9431_ - _e9414_);
                                                let _e9563_ = (_e9435_ - _e9419_);
                                                let _e9566_ = bitcast<f32>((bitcast<u32>(_e9336_) & 2147483647u));
                                                let _e9569_ = bitcast<f32>((bitcast<u32>(_e9341_) & 2147483647u));
                                                let _e9572_ = bitcast<f32>((bitcast<u32>(_e9346_) & 2147483647u));
                                                let _e9575_ = bitcast<f32>((bitcast<u32>(_e9351_) & 2147483647u));
                                                let _e9578_ = bitcast<f32>((bitcast<u32>(_e9384_) & 2147483647u));
                                                let _e9581_ = bitcast<f32>((bitcast<u32>(_e9389_) & 2147483647u));
                                                let _e9584_ = bitcast<f32>((bitcast<u32>(_e9394_) & 2147483647u));
                                                let _e9587_ = bitcast<f32>((bitcast<u32>(_e9399_) & 2147483647u));
                                                if (_e9566_ != _e9566_) {
                                                    phi_32134_ = true;
                                                } else {
                                                    phi_32134_ = (_e9578_ >= _e9566_);
                                                }
                                                let _e9591_ = phi_32134_;
                                                let _e9592_ = select(_e9566_, _e9578_, _e9591_);
                                                if (_e9569_ != _e9569_) {
                                                    phi_32149_ = true;
                                                } else {
                                                    phi_32149_ = (_e9581_ >= _e9569_);
                                                }
                                                let _e9596_ = phi_32149_;
                                                let _e9597_ = select(_e9569_, _e9581_, _e9596_);
                                                if (_e9572_ != _e9572_) {
                                                    phi_32164_ = true;
                                                } else {
                                                    phi_32164_ = (_e9584_ >= _e9572_);
                                                }
                                                let _e9601_ = phi_32164_;
                                                let _e9602_ = select(_e9572_, _e9584_, _e9601_);
                                                if (_e9575_ != _e9575_) {
                                                    phi_32179_ = true;
                                                } else {
                                                    phi_32179_ = (_e9587_ >= _e9575_);
                                                }
                                                let _e9606_ = phi_32179_;
                                                let _e9607_ = select(_e9575_, _e9587_, _e9606_);
                                                let _e9612_ = (1f - (_e9532_ + _e9536_));
                                                let _e9613_ = (1f - (_e9533_ + _e9537_));
                                                let _e9614_ = (1f - (_e9534_ + _e9538_));
                                                let _e9615_ = (1f - (_e9535_ + _e9539_));
                                                let _e9641_ = select(((_e9520_ * _e9612_) * ((_e9612_ * _e9612_) + ((4f * _e9532_) * _e9536_))), 0f, (_e9592_ <= 0f));
                                                let _e9643_ = select(((_e9521_ * _e9613_) * ((_e9613_ * _e9613_) + ((4f * _e9533_) * _e9537_))), 0f, (_e9597_ <= 0f));
                                                let _e9645_ = select(((_e9522_ * _e9614_) * ((_e9614_ * _e9614_) + ((4f * _e9534_) * _e9538_))), 0f, (_e9602_ <= 0f));
                                                let _e9647_ = select(((_e9523_ * _e9615_) * ((_e9615_ * _e9615_) + ((4f * _e9535_) * _e9539_))), 0f, (_e9607_ <= 0f));
                                                if (_e9592_ <= 1f) {
                                                    if (_e9597_ <= 1f) {
                                                        let _e9651_ = (_e9602_ <= 1f);
                                                        if _e9651_ {
                                                            phi_21319_ = (_e9607_ <= 1f);
                                                        } else {
                                                            phi_21319_ = bool();
                                                        }
                                                        let _e9654_ = phi_21319_;
                                                        phi_21321_ = _e9654_;
                                                        phi_21322_ = select(true, false, _e9651_);
                                                    } else {
                                                        phi_21321_ = bool();
                                                        phi_21322_ = true;
                                                    }
                                                    let _e9657_ = phi_21321_;
                                                    let _e9659_ = phi_21322_;
                                                    phi_21323_ = _e9657_;
                                                    phi_21324_ = _e9659_;
                                                } else {
                                                    phi_21323_ = bool();
                                                    phi_21324_ = true;
                                                }
                                                let _e9661_ = phi_21323_;
                                                let _e9663_ = phi_21324_;
                                                if select(_e9661_, false, _e9663_) {
                                                    phi_21561_ = type_32_(array<f32, 4>(_e9641_, _e9643_, _e9645_, _e9647_));
                                                } else {
                                                    if (_e9560_ != _e9560_) {
                                                        phi_32194_ = true;
                                                    } else {
                                                        phi_32194_ = (0.000001f >= _e9560_);
                                                    }
                                                    let _e9668_ = phi_32194_;
                                                    let _e9669_ = select(_e9560_, 0.000001f, _e9668_);
                                                    if (_e9561_ != _e9561_) {
                                                        phi_32209_ = true;
                                                    } else {
                                                        phi_32209_ = (0.000001f >= _e9561_);
                                                    }
                                                    let _e9673_ = phi_32209_;
                                                    let _e9674_ = select(_e9561_, 0.000001f, _e9673_);
                                                    if (_e9562_ != _e9562_) {
                                                        phi_32224_ = true;
                                                    } else {
                                                        phi_32224_ = (0.000001f >= _e9562_);
                                                    }
                                                    let _e9678_ = phi_32224_;
                                                    let _e9679_ = select(_e9562_, 0.000001f, _e9678_);
                                                    if (_e9563_ != _e9563_) {
                                                        phi_32239_ = true;
                                                    } else {
                                                        phi_32239_ = (0.000001f >= _e9563_);
                                                    }
                                                    let _e9683_ = phi_32239_;
                                                    let _e9684_ = select(_e9563_, 0.000001f, _e9683_);
                                                    let _e9687_ = bitcast<f32>((2129859011u - bitcast<u32>(_e9669_)));
                                                    let _e9690_ = bitcast<f32>((2129859011u - bitcast<u32>(_e9674_)));
                                                    let _e9693_ = bitcast<f32>((2129859011u - bitcast<u32>(_e9679_)));
                                                    let _e9696_ = bitcast<f32>((2129859011u - bitcast<u32>(_e9684_)));
                                                    let _e9706_ = (_e9687_ + (_e9687_ * (1f - (_e9669_ * _e9687_))));
                                                    let _e9708_ = (_e9690_ + (_e9690_ * (1f - (_e9674_ * _e9690_))));
                                                    let _e9710_ = (_e9693_ + (_e9693_ * (1f - (_e9679_ * _e9693_))));
                                                    let _e9712_ = (_e9696_ + (_e9696_ * (1f - (_e9684_ * _e9696_))));
                                                    phi_21561_ = type_32_(array<f32, 4>(select(select(select(_e9641_, ((select(_e9524_, 0f, _e9543_) * _e9641_) * (_e9706_ + (_e9706_ * (1f - (_e9669_ * _e9706_))))), (select((select(0f, 1f, (-1f <= _e9404_)) * select(0f, 1f, (_e9423_ <= 1f))), 1f, (_e9560_ <= 0.000001f)) <= 0f)), 0f, (1f <= _e9404_)), 0f, (_e9423_ <= -1f)), select(select(select(_e9643_, ((select(_e9525_, 0f, _e9548_) * _e9643_) * (_e9708_ + (_e9708_ * (1f - (_e9674_ * _e9708_))))), (select((select(0f, 1f, (-1f <= _e9409_)) * select(0f, 1f, (_e9427_ <= 1f))), 1f, (_e9561_ <= 0.000001f)) <= 0f)), 0f, (1f <= _e9409_)), 0f, (_e9427_ <= -1f)), select(select(select(_e9645_, ((select(_e9526_, 0f, _e9553_) * _e9645_) * (_e9710_ + (_e9710_ * (1f - (_e9679_ * _e9710_))))), (select((select(0f, 1f, (-1f <= _e9414_)) * select(0f, 1f, (_e9431_ <= 1f))), 1f, (_e9562_ <= 0.000001f)) <= 0f)), 0f, (1f <= _e9414_)), 0f, (_e9431_ <= -1f)), select(select(select(_e9647_, ((select(_e9527_, 0f, _e9558_) * _e9647_) * (_e9712_ + (_e9712_ * (1f - (_e9684_ * _e9712_))))), (select((select(0f, 1f, (-1f <= _e9419_)) * select(0f, 1f, (_e9435_ <= 1f))), 1f, (_e9563_ <= 0.000001f)) <= 0f)), 0f, (1f <= _e9419_)), 0f, (_e9435_ <= -1f))));
                                                }
                                                let _e9793_ = phi_21561_;
                                                phi_21597_ = type_33_(type_32_(array<f32, 4>(((_e9187_ * (1f - _e8477_)) + (_e8477_ * _e9793_.member[0])), ((_e9189_ * (1f - _e8482_)) + (_e8482_ * _e9793_.member[1])), ((_e9191_ * (1f - _e8487_)) + (_e8487_ * _e9793_.member[2])), ((_e9193_ * (1f - _e8492_)) + (_e8492_ * _e9793_.member[3])))), type_32_(_e9239_), type_32_(_e8621_));
                                            }
                                            let _e9828_ = phi_21597_;
                                            let _e9845_ = select(0f, _e479_.x, (bitcast<f32>((bitcast<u32>(_e479_.x) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e9847_ = select(0f, _e479_.y, (bitcast<f32>((bitcast<u32>(_e479_.y) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e9849_ = select(0f, _e479_.z, (bitcast<f32>((bitcast<u32>(_e479_.z) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e9851_ = select(0f, _e479_.w, (bitcast<f32>((bitcast<u32>(_e479_.w) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e9852_ = (_e9845_ != _e9845_);
                                            if _e9852_ {
                                                phi_32254_ = true;
                                            } else {
                                                phi_32254_ = (0f >= _e9845_);
                                            }
                                            let _e9855_ = phi_32254_;
                                            let _e9856_ = select(_e9845_, 0f, _e9855_);
                                            let _e9857_ = (_e9847_ != _e9847_);
                                            if _e9857_ {
                                                phi_32269_ = true;
                                            } else {
                                                phi_32269_ = (0f >= _e9847_);
                                            }
                                            let _e9860_ = phi_32269_;
                                            let _e9861_ = select(_e9847_, 0f, _e9860_);
                                            let _e9862_ = (_e9849_ != _e9849_);
                                            if _e9862_ {
                                                phi_32284_ = true;
                                            } else {
                                                phi_32284_ = (0f >= _e9849_);
                                            }
                                            let _e9865_ = phi_32284_;
                                            let _e9866_ = select(_e9849_, 0f, _e9865_);
                                            let _e9867_ = (_e9851_ != _e9851_);
                                            if _e9867_ {
                                                phi_32299_ = true;
                                            } else {
                                                phi_32299_ = (0f >= _e9851_);
                                            }
                                            let _e9870_ = phi_32299_;
                                            let _e9871_ = select(_e9851_, 0f, _e9870_);
                                            if (_e9856_ != _e9856_) {
                                                phi_32314_ = true;
                                            } else {
                                                phi_32314_ = (1000000000000f <= _e9856_);
                                            }
                                            let _e9875_ = phi_32314_;
                                            if (_e9861_ != _e9861_) {
                                                phi_32329_ = true;
                                            } else {
                                                phi_32329_ = (1000000000000f <= _e9861_);
                                            }
                                            let _e9880_ = phi_32329_;
                                            if (_e9866_ != _e9866_) {
                                                phi_32344_ = true;
                                            } else {
                                                phi_32344_ = (1000000000000f <= _e9866_);
                                            }
                                            let _e9885_ = phi_32344_;
                                            if (_e9871_ != _e9871_) {
                                                phi_32359_ = true;
                                            } else {
                                                phi_32359_ = (1000000000000f <= _e9871_);
                                            }
                                            let _e9890_ = phi_32359_;
                                            let _e9905_ = select(0f, _e486_.x, (bitcast<f32>((bitcast<u32>(_e486_.x) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e9907_ = select(0f, _e486_.y, (bitcast<f32>((bitcast<u32>(_e486_.y) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e9909_ = select(0f, _e486_.z, (bitcast<f32>((bitcast<u32>(_e486_.z) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e9911_ = select(0f, _e486_.w, (bitcast<f32>((bitcast<u32>(_e486_.w) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e9912_ = (_e9905_ != _e9905_);
                                            if _e9912_ {
                                                phi_32374_ = true;
                                            } else {
                                                phi_32374_ = (0f >= _e9905_);
                                            }
                                            let _e9915_ = phi_32374_;
                                            let _e9916_ = select(_e9905_, 0f, _e9915_);
                                            let _e9917_ = (_e9907_ != _e9907_);
                                            if _e9917_ {
                                                phi_32389_ = true;
                                            } else {
                                                phi_32389_ = (0f >= _e9907_);
                                            }
                                            let _e9920_ = phi_32389_;
                                            let _e9921_ = select(_e9907_, 0f, _e9920_);
                                            let _e9922_ = (_e9909_ != _e9909_);
                                            if _e9922_ {
                                                phi_32404_ = true;
                                            } else {
                                                phi_32404_ = (0f >= _e9909_);
                                            }
                                            let _e9925_ = phi_32404_;
                                            let _e9926_ = select(_e9909_, 0f, _e9925_);
                                            let _e9927_ = (_e9911_ != _e9911_);
                                            if _e9927_ {
                                                phi_32419_ = true;
                                            } else {
                                                phi_32419_ = (0f >= _e9911_);
                                            }
                                            let _e9930_ = phi_32419_;
                                            let _e9931_ = select(_e9911_, 0f, _e9930_);
                                            if (_e9916_ != _e9916_) {
                                                phi_32434_ = true;
                                            } else {
                                                phi_32434_ = (1000000000000f <= _e9916_);
                                            }
                                            let _e9935_ = phi_32434_;
                                            if (_e9921_ != _e9921_) {
                                                phi_32449_ = true;
                                            } else {
                                                phi_32449_ = (1000000000000f <= _e9921_);
                                            }
                                            let _e9940_ = phi_32449_;
                                            if (_e9926_ != _e9926_) {
                                                phi_32464_ = true;
                                            } else {
                                                phi_32464_ = (1000000000000f <= _e9926_);
                                            }
                                            let _e9945_ = phi_32464_;
                                            if (_e9931_ != _e9931_) {
                                                phi_32479_ = true;
                                            } else {
                                                phi_32479_ = (1000000000000f <= _e9931_);
                                            }
                                            let _e9950_ = phi_32479_;
                                            let _e9954_ = bitcast<u32>(_e6971_.member[0]);
                                            let _e9955_ = (_e9954_ & 2139095040u);
                                            if (_e9955_ == 2139095040u) {
                                                phi_21702_ = true;
                                            } else {
                                                phi_21702_ = (_e9955_ == 0u);
                                            }
                                            let _e9959_ = phi_21702_;
                                            let _e9964_ = bitcast<u32>(_e6971_.member[1]);
                                            let _e9965_ = (_e9964_ & 2139095040u);
                                            if (_e9965_ == 2139095040u) {
                                                phi_21719_ = true;
                                            } else {
                                                phi_21719_ = (_e9965_ == 0u);
                                            }
                                            let _e9969_ = phi_21719_;
                                            let _e9974_ = bitcast<u32>(_e6971_.member[2]);
                                            let _e9975_ = (_e9974_ & 2139095040u);
                                            if (_e9975_ == 2139095040u) {
                                                phi_21736_ = true;
                                            } else {
                                                phi_21736_ = (_e9975_ == 0u);
                                            }
                                            let _e9979_ = phi_21736_;
                                            let _e9984_ = bitcast<u32>(_e6971_.member[3]);
                                            let _e9985_ = (_e9984_ & 2139095040u);
                                            if (_e9985_ == 2139095040u) {
                                                phi_21753_ = true;
                                            } else {
                                                phi_21753_ = (_e9985_ == 0u);
                                            }
                                            let _e9989_ = phi_21753_;
                                            let _e9994_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e9954_, 0u, _e9959_))) & 2147483647u));
                                            let _e9997_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e9964_, 0u, _e9969_))) & 2147483647u));
                                            let _e10000_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e9974_, 0u, _e9979_))) & 2147483647u));
                                            let _e10003_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e9984_, 0u, _e9989_))) & 2147483647u));
                                            if (_e9994_ != _e9994_) {
                                                phi_32494_ = true;
                                            } else {
                                                phi_32494_ = (1000000f <= _e9994_);
                                            }
                                            let _e10007_ = phi_32494_;
                                            if (_e9997_ != _e9997_) {
                                                phi_32509_ = true;
                                            } else {
                                                phi_32509_ = (1000000f <= _e9997_);
                                            }
                                            let _e10012_ = phi_32509_;
                                            if (_e10000_ != _e10000_) {
                                                phi_32524_ = true;
                                            } else {
                                                phi_32524_ = (1000000f <= _e10000_);
                                            }
                                            let _e10017_ = phi_32524_;
                                            if (_e10003_ != _e10003_) {
                                                phi_32539_ = true;
                                            } else {
                                                phi_32539_ = (1000000f <= _e10003_);
                                            }
                                            let _e10022_ = phi_32539_;
                                            let _e10030_ = (((select(_e9856_, 1000000000000f, _e9875_) * select(_e9994_, 1000000f, _e10007_)) + (select(_e9861_, 1000000000000f, _e9880_) * select(_e9997_, 1000000f, _e10012_))) + ((select(_e9866_, 1000000000000f, _e9885_) * select(_e10000_, 1000000f, _e10017_)) + (select(_e9871_, 1000000000000f, _e9890_) * select(_e10003_, 1000000f, _e10022_))));
                                            let _e10031_ = (select(_e9916_, 1000000000000f, _e9935_) * _e10030_);
                                            let _e10032_ = (select(_e9921_, 1000000000000f, _e9940_) * _e10030_);
                                            let _e10033_ = (select(_e9926_, 1000000000000f, _e9945_) * _e10030_);
                                            let _e10034_ = (select(_e9931_, 1000000000000f, _e9950_) * _e10030_);
                                            if (_e10031_ != _e10031_) {
                                                phi_32554_ = true;
                                            } else {
                                                phi_32554_ = (1000000000000f <= _e10031_);
                                            }
                                            let _e10038_ = phi_32554_;
                                            let _e10039_ = select(_e10031_, 1000000000000f, _e10038_);
                                            if (_e10032_ != _e10032_) {
                                                phi_32569_ = true;
                                            } else {
                                                phi_32569_ = (1000000000000f <= _e10032_);
                                            }
                                            let _e10043_ = phi_32569_;
                                            let _e10044_ = select(_e10032_, 1000000000000f, _e10043_);
                                            if (_e10033_ != _e10033_) {
                                                phi_32584_ = true;
                                            } else {
                                                phi_32584_ = (1000000000000f <= _e10033_);
                                            }
                                            let _e10048_ = phi_32584_;
                                            let _e10049_ = select(_e10033_, 1000000000000f, _e10048_);
                                            if (_e10034_ != _e10034_) {
                                                phi_32599_ = true;
                                            } else {
                                                phi_32599_ = (1000000000000f <= _e10034_);
                                            }
                                            let _e10053_ = phi_32599_;
                                            let _e10054_ = select(_e10034_, 1000000000000f, _e10053_);
                                            let _e10055_ = (1f + _e10039_);
                                            let _e10056_ = (1f + _e10044_);
                                            let _e10057_ = (1f + _e10049_);
                                            let _e10058_ = (1f + _e10054_);
                                            let _e10061_ = bitcast<f32>((2129859011u - bitcast<u32>(_e10055_)));
                                            let _e10064_ = bitcast<f32>((2129859011u - bitcast<u32>(_e10056_)));
                                            let _e10067_ = bitcast<f32>((2129859011u - bitcast<u32>(_e10057_)));
                                            let _e10070_ = bitcast<f32>((2129859011u - bitcast<u32>(_e10058_)));
                                            let _e10080_ = (_e10061_ + (_e10061_ * (1f - (_e10055_ * _e10061_))));
                                            let _e10082_ = (_e10064_ + (_e10064_ * (1f - (_e10056_ * _e10064_))));
                                            let _e10084_ = (_e10067_ + (_e10067_ * (1f - (_e10057_ * _e10067_))));
                                            let _e10086_ = (_e10070_ + (_e10070_ * (1f - (_e10058_ * _e10070_))));
                                            let _e10096_ = (_e10080_ + (_e10080_ * (1f - (_e10055_ * _e10080_))));
                                            let _e10098_ = (_e10082_ + (_e10082_ * (1f - (_e10056_ * _e10082_))));
                                            let _e10100_ = (_e10084_ + (_e10084_ * (1f - (_e10057_ * _e10084_))));
                                            let _e10102_ = (_e10086_ + (_e10086_ * (1f - (_e10058_ * _e10086_))));
                                            if (_e10096_ != _e10096_) {
                                                phi_32614_ = true;
                                            } else {
                                                phi_32614_ = (0f >= _e10096_);
                                            }
                                            let _e10106_ = phi_32614_;
                                            let _e10107_ = select(_e10096_, 0f, _e10106_);
                                            if (_e10098_ != _e10098_) {
                                                phi_32629_ = true;
                                            } else {
                                                phi_32629_ = (0f >= _e10098_);
                                            }
                                            let _e10111_ = phi_32629_;
                                            let _e10112_ = select(_e10098_, 0f, _e10111_);
                                            if (_e10100_ != _e10100_) {
                                                phi_32644_ = true;
                                            } else {
                                                phi_32644_ = (0f >= _e10100_);
                                            }
                                            let _e10116_ = phi_32644_;
                                            let _e10117_ = select(_e10100_, 0f, _e10116_);
                                            if (_e10102_ != _e10102_) {
                                                phi_32659_ = true;
                                            } else {
                                                phi_32659_ = (0f >= _e10102_);
                                            }
                                            let _e10121_ = phi_32659_;
                                            let _e10122_ = select(_e10102_, 0f, _e10121_);
                                            if (_e10107_ != _e10107_) {
                                                phi_32674_ = true;
                                            } else {
                                                phi_32674_ = (1f <= _e10107_);
                                            }
                                            let _e10126_ = phi_32674_;
                                            if (_e10112_ != _e10112_) {
                                                phi_32689_ = true;
                                            } else {
                                                phi_32689_ = (1f <= _e10112_);
                                            }
                                            let _e10131_ = phi_32689_;
                                            if (_e10117_ != _e10117_) {
                                                phi_32704_ = true;
                                            } else {
                                                phi_32704_ = (1f <= _e10117_);
                                            }
                                            let _e10136_ = phi_32704_;
                                            if (_e10122_ != _e10122_) {
                                                phi_32719_ = true;
                                            } else {
                                                phi_32719_ = (1f <= _e10122_);
                                            }
                                            let _e10141_ = phi_32719_;
                                            let _e10144_ = select(select(_e10107_, 1f, _e10126_), 1f, (_e10039_ <= 0f));
                                            let _e10146_ = select(select(_e10112_, 1f, _e10131_), 1f, (_e10044_ <= 0f));
                                            let _e10148_ = select(select(_e10117_, 1f, _e10136_), 1f, (_e10049_ <= 0f));
                                            let _e10150_ = select(select(_e10122_, 1f, _e10141_), 1f, (_e10054_ <= 0f));
                                            if _e9852_ {
                                                phi_32734_ = true;
                                            } else {
                                                phi_32734_ = (0f >= _e9845_);
                                            }
                                            let _e10154_ = phi_32734_;
                                            let _e10155_ = select(_e9845_, 0f, _e10154_);
                                            if _e9857_ {
                                                phi_32749_ = true;
                                            } else {
                                                phi_32749_ = (0f >= _e9847_);
                                            }
                                            let _e10158_ = phi_32749_;
                                            let _e10159_ = select(_e9847_, 0f, _e10158_);
                                            if _e9862_ {
                                                phi_32764_ = true;
                                            } else {
                                                phi_32764_ = (0f >= _e9849_);
                                            }
                                            let _e10162_ = phi_32764_;
                                            let _e10163_ = select(_e9849_, 0f, _e10162_);
                                            if _e9867_ {
                                                phi_32779_ = true;
                                            } else {
                                                phi_32779_ = (0f >= _e9851_);
                                            }
                                            let _e10166_ = phi_32779_;
                                            let _e10167_ = select(_e9851_, 0f, _e10166_);
                                            if (_e10155_ != _e10155_) {
                                                phi_32794_ = true;
                                            } else {
                                                phi_32794_ = (1000000000000f <= _e10155_);
                                            }
                                            let _e10171_ = phi_32794_;
                                            if (_e10159_ != _e10159_) {
                                                phi_32809_ = true;
                                            } else {
                                                phi_32809_ = (1000000000000f <= _e10159_);
                                            }
                                            let _e10176_ = phi_32809_;
                                            if (_e10163_ != _e10163_) {
                                                phi_32824_ = true;
                                            } else {
                                                phi_32824_ = (1000000000000f <= _e10163_);
                                            }
                                            let _e10181_ = phi_32824_;
                                            if (_e10167_ != _e10167_) {
                                                phi_32839_ = true;
                                            } else {
                                                phi_32839_ = (1000000000000f <= _e10167_);
                                            }
                                            let _e10186_ = phi_32839_;
                                            if _e9912_ {
                                                phi_32854_ = true;
                                            } else {
                                                phi_32854_ = (0f >= _e9905_);
                                            }
                                            let _e10190_ = phi_32854_;
                                            let _e10191_ = select(_e9905_, 0f, _e10190_);
                                            if _e9917_ {
                                                phi_32869_ = true;
                                            } else {
                                                phi_32869_ = (0f >= _e9907_);
                                            }
                                            let _e10194_ = phi_32869_;
                                            let _e10195_ = select(_e9907_, 0f, _e10194_);
                                            if _e9922_ {
                                                phi_32884_ = true;
                                            } else {
                                                phi_32884_ = (0f >= _e9909_);
                                            }
                                            let _e10198_ = phi_32884_;
                                            let _e10199_ = select(_e9909_, 0f, _e10198_);
                                            if _e9927_ {
                                                phi_32899_ = true;
                                            } else {
                                                phi_32899_ = (0f >= _e9911_);
                                            }
                                            let _e10202_ = phi_32899_;
                                            let _e10203_ = select(_e9911_, 0f, _e10202_);
                                            if (_e10191_ != _e10191_) {
                                                phi_32914_ = true;
                                            } else {
                                                phi_32914_ = (1000000000000f <= _e10191_);
                                            }
                                            let _e10207_ = phi_32914_;
                                            if (_e10195_ != _e10195_) {
                                                phi_32929_ = true;
                                            } else {
                                                phi_32929_ = (1000000000000f <= _e10195_);
                                            }
                                            let _e10212_ = phi_32929_;
                                            if (_e10199_ != _e10199_) {
                                                phi_32944_ = true;
                                            } else {
                                                phi_32944_ = (1000000000000f <= _e10199_);
                                            }
                                            let _e10217_ = phi_32944_;
                                            if (_e10203_ != _e10203_) {
                                                phi_32959_ = true;
                                            } else {
                                                phi_32959_ = (1000000000000f <= _e10203_);
                                            }
                                            let _e10222_ = phi_32959_;
                                            let _e10226_ = bitcast<u32>(_e6969_.member[0]);
                                            let _e10227_ = (_e10226_ & 2139095040u);
                                            if (_e10227_ == 2139095040u) {
                                                phi_21972_ = true;
                                            } else {
                                                phi_21972_ = (_e10227_ == 0u);
                                            }
                                            let _e10231_ = phi_21972_;
                                            let _e10236_ = bitcast<u32>(_e6969_.member[1]);
                                            let _e10237_ = (_e10236_ & 2139095040u);
                                            if (_e10237_ == 2139095040u) {
                                                phi_21989_ = true;
                                            } else {
                                                phi_21989_ = (_e10237_ == 0u);
                                            }
                                            let _e10241_ = phi_21989_;
                                            let _e10246_ = bitcast<u32>(_e6969_.member[2]);
                                            let _e10247_ = (_e10246_ & 2139095040u);
                                            if (_e10247_ == 2139095040u) {
                                                phi_22006_ = true;
                                            } else {
                                                phi_22006_ = (_e10247_ == 0u);
                                            }
                                            let _e10251_ = phi_22006_;
                                            let _e10256_ = bitcast<u32>(_e6969_.member[3]);
                                            let _e10257_ = (_e10256_ & 2139095040u);
                                            if (_e10257_ == 2139095040u) {
                                                phi_22023_ = true;
                                            } else {
                                                phi_22023_ = (_e10257_ == 0u);
                                            }
                                            let _e10261_ = phi_22023_;
                                            let _e10266_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e10226_, 0u, _e10231_))) & 2147483647u));
                                            let _e10269_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e10236_, 0u, _e10241_))) & 2147483647u));
                                            let _e10272_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e10246_, 0u, _e10251_))) & 2147483647u));
                                            let _e10275_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e10256_, 0u, _e10261_))) & 2147483647u));
                                            if (_e10266_ != _e10266_) {
                                                phi_32974_ = true;
                                            } else {
                                                phi_32974_ = (1000000f <= _e10266_);
                                            }
                                            let _e10279_ = phi_32974_;
                                            if (_e10269_ != _e10269_) {
                                                phi_32989_ = true;
                                            } else {
                                                phi_32989_ = (1000000f <= _e10269_);
                                            }
                                            let _e10284_ = phi_32989_;
                                            if (_e10272_ != _e10272_) {
                                                phi_33004_ = true;
                                            } else {
                                                phi_33004_ = (1000000f <= _e10272_);
                                            }
                                            let _e10289_ = phi_33004_;
                                            if (_e10275_ != _e10275_) {
                                                phi_33019_ = true;
                                            } else {
                                                phi_33019_ = (1000000f <= _e10275_);
                                            }
                                            let _e10294_ = phi_33019_;
                                            let _e10302_ = (((select(_e10155_, 1000000000000f, _e10171_) * select(_e10266_, 1000000f, _e10279_)) + (select(_e10159_, 1000000000000f, _e10176_) * select(_e10269_, 1000000f, _e10284_))) + ((select(_e10163_, 1000000000000f, _e10181_) * select(_e10272_, 1000000f, _e10289_)) + (select(_e10167_, 1000000000000f, _e10186_) * select(_e10275_, 1000000f, _e10294_))));
                                            let _e10303_ = (select(_e10191_, 1000000000000f, _e10207_) * _e10302_);
                                            let _e10304_ = (select(_e10195_, 1000000000000f, _e10212_) * _e10302_);
                                            let _e10305_ = (select(_e10199_, 1000000000000f, _e10217_) * _e10302_);
                                            let _e10306_ = (select(_e10203_, 1000000000000f, _e10222_) * _e10302_);
                                            if (_e10303_ != _e10303_) {
                                                phi_33034_ = true;
                                            } else {
                                                phi_33034_ = (1000000000000f <= _e10303_);
                                            }
                                            let _e10310_ = phi_33034_;
                                            let _e10311_ = select(_e10303_, 1000000000000f, _e10310_);
                                            if (_e10304_ != _e10304_) {
                                                phi_33049_ = true;
                                            } else {
                                                phi_33049_ = (1000000000000f <= _e10304_);
                                            }
                                            let _e10315_ = phi_33049_;
                                            let _e10316_ = select(_e10304_, 1000000000000f, _e10315_);
                                            if (_e10305_ != _e10305_) {
                                                phi_33064_ = true;
                                            } else {
                                                phi_33064_ = (1000000000000f <= _e10305_);
                                            }
                                            let _e10320_ = phi_33064_;
                                            let _e10321_ = select(_e10305_, 1000000000000f, _e10320_);
                                            if (_e10306_ != _e10306_) {
                                                phi_33079_ = true;
                                            } else {
                                                phi_33079_ = (1000000000000f <= _e10306_);
                                            }
                                            let _e10325_ = phi_33079_;
                                            let _e10326_ = select(_e10306_, 1000000000000f, _e10325_);
                                            let _e10327_ = (1f + _e10311_);
                                            let _e10328_ = (1f + _e10316_);
                                            let _e10329_ = (1f + _e10321_);
                                            let _e10330_ = (1f + _e10326_);
                                            let _e10333_ = bitcast<f32>((2129859011u - bitcast<u32>(_e10327_)));
                                            let _e10336_ = bitcast<f32>((2129859011u - bitcast<u32>(_e10328_)));
                                            let _e10339_ = bitcast<f32>((2129859011u - bitcast<u32>(_e10329_)));
                                            let _e10342_ = bitcast<f32>((2129859011u - bitcast<u32>(_e10330_)));
                                            let _e10352_ = (_e10333_ + (_e10333_ * (1f - (_e10327_ * _e10333_))));
                                            let _e10354_ = (_e10336_ + (_e10336_ * (1f - (_e10328_ * _e10336_))));
                                            let _e10356_ = (_e10339_ + (_e10339_ * (1f - (_e10329_ * _e10339_))));
                                            let _e10358_ = (_e10342_ + (_e10342_ * (1f - (_e10330_ * _e10342_))));
                                            let _e10368_ = (_e10352_ + (_e10352_ * (1f - (_e10327_ * _e10352_))));
                                            let _e10370_ = (_e10354_ + (_e10354_ * (1f - (_e10328_ * _e10354_))));
                                            let _e10372_ = (_e10356_ + (_e10356_ * (1f - (_e10329_ * _e10356_))));
                                            let _e10374_ = (_e10358_ + (_e10358_ * (1f - (_e10330_ * _e10358_))));
                                            if (_e10368_ != _e10368_) {
                                                phi_33094_ = true;
                                            } else {
                                                phi_33094_ = (0f >= _e10368_);
                                            }
                                            let _e10378_ = phi_33094_;
                                            let _e10379_ = select(_e10368_, 0f, _e10378_);
                                            if (_e10370_ != _e10370_) {
                                                phi_33109_ = true;
                                            } else {
                                                phi_33109_ = (0f >= _e10370_);
                                            }
                                            let _e10383_ = phi_33109_;
                                            let _e10384_ = select(_e10370_, 0f, _e10383_);
                                            if (_e10372_ != _e10372_) {
                                                phi_33124_ = true;
                                            } else {
                                                phi_33124_ = (0f >= _e10372_);
                                            }
                                            let _e10388_ = phi_33124_;
                                            let _e10389_ = select(_e10372_, 0f, _e10388_);
                                            if (_e10374_ != _e10374_) {
                                                phi_33139_ = true;
                                            } else {
                                                phi_33139_ = (0f >= _e10374_);
                                            }
                                            let _e10393_ = phi_33139_;
                                            let _e10394_ = select(_e10374_, 0f, _e10393_);
                                            if (_e10379_ != _e10379_) {
                                                phi_33154_ = true;
                                            } else {
                                                phi_33154_ = (1f <= _e10379_);
                                            }
                                            let _e10398_ = phi_33154_;
                                            if (_e10384_ != _e10384_) {
                                                phi_33169_ = true;
                                            } else {
                                                phi_33169_ = (1f <= _e10384_);
                                            }
                                            let _e10403_ = phi_33169_;
                                            if (_e10389_ != _e10389_) {
                                                phi_33184_ = true;
                                            } else {
                                                phi_33184_ = (1f <= _e10389_);
                                            }
                                            let _e10408_ = phi_33184_;
                                            if (_e10394_ != _e10394_) {
                                                phi_33199_ = true;
                                            } else {
                                                phi_33199_ = (1f <= _e10394_);
                                            }
                                            let _e10413_ = phi_33199_;
                                            let _e10416_ = select(select(_e10379_, 1f, _e10398_), 1f, (_e10311_ <= 0f));
                                            let _e10418_ = select(select(_e10384_, 1f, _e10403_), 1f, (_e10316_ <= 0f));
                                            let _e10420_ = select(select(_e10389_, 1f, _e10408_), 1f, (_e10321_ <= 0f));
                                            let _e10422_ = select(select(_e10394_, 1f, _e10413_), 1f, (_e10326_ <= 0f));
                                            let _e10513_ = bitcast<u32>(((_e1006_ * _e10144_) * ((_e1061_ * _e8449_.member.member[0]) + (_e790_ * (_e6963_.member[0] * _e6967_.member[0])))));
                                            let _e10514_ = (_e10513_ & 2139095040u);
                                            if (_e10514_ == 2139095040u) {
                                                phi_22225_ = true;
                                            } else {
                                                phi_22225_ = (_e10514_ == 0u);
                                            }
                                            let _e10518_ = phi_22225_;
                                            let _e10521_ = bitcast<u32>(((_e1024_ * _e10146_) * ((_e1062_ * _e8449_.member.member[1]) + (_e808_ * (_e6963_.member[1] * _e6967_.member[1])))));
                                            let _e10522_ = (_e10521_ & 2139095040u);
                                            if (_e10522_ == 2139095040u) {
                                                phi_22241_ = true;
                                            } else {
                                                phi_22241_ = (_e10522_ == 0u);
                                            }
                                            let _e10526_ = phi_22241_;
                                            let _e10529_ = bitcast<u32>(((_e1042_ * _e10148_) * ((_e1063_ * _e8449_.member.member[2]) + (_e826_ * (_e6963_.member[2] * _e6967_.member[2])))));
                                            let _e10530_ = (_e10529_ & 2139095040u);
                                            if (_e10530_ == 2139095040u) {
                                                phi_22257_ = true;
                                            } else {
                                                phi_22257_ = (_e10530_ == 0u);
                                            }
                                            let _e10534_ = phi_22257_;
                                            let _e10537_ = bitcast<u32>(((_e1060_ * _e10150_) * ((_e1064_ * _e8449_.member.member[3]) + (_e844_ * (_e6963_.member[3] * _e6967_.member[3])))));
                                            let _e10538_ = (_e10537_ & 2139095040u);
                                            if (_e10538_ == 2139095040u) {
                                                phi_22273_ = true;
                                            } else {
                                                phi_22273_ = (_e10538_ == 0u);
                                            }
                                            let _e10542_ = phi_22273_;
                                            let _e10553_ = bitcast<u32>(((_e1006_ * _e10416_) * ((_e1061_ * _e9828_.member.member[0]) + (_e790_ * (_e6961_.member[0] * _e6965_.member[0])))));
                                            let _e10554_ = (_e10553_ & 2139095040u);
                                            if (_e10554_ == 2139095040u) {
                                                phi_22297_ = true;
                                            } else {
                                                phi_22297_ = (_e10554_ == 0u);
                                            }
                                            let _e10558_ = phi_22297_;
                                            let _e10561_ = bitcast<u32>(((_e1024_ * _e10418_) * ((_e1062_ * _e9828_.member.member[1]) + (_e808_ * (_e6961_.member[1] * _e6965_.member[1])))));
                                            let _e10562_ = (_e10561_ & 2139095040u);
                                            if (_e10562_ == 2139095040u) {
                                                phi_22313_ = true;
                                            } else {
                                                phi_22313_ = (_e10562_ == 0u);
                                            }
                                            let _e10566_ = phi_22313_;
                                            let _e10569_ = bitcast<u32>(((_e1042_ * _e10420_) * ((_e1063_ * _e9828_.member.member[2]) + (_e826_ * (_e6961_.member[2] * _e6965_.member[2])))));
                                            let _e10570_ = (_e10569_ & 2139095040u);
                                            if (_e10570_ == 2139095040u) {
                                                phi_22329_ = true;
                                            } else {
                                                phi_22329_ = (_e10570_ == 0u);
                                            }
                                            let _e10574_ = phi_22329_;
                                            let _e10577_ = bitcast<u32>(((_e1060_ * _e10422_) * ((_e1064_ * _e9828_.member.member[3]) + (_e844_ * (_e6961_.member[3] * _e6965_.member[3])))));
                                            let _e10578_ = (_e10577_ & 2139095040u);
                                            if (_e10578_ == 2139095040u) {
                                                phi_22345_ = true;
                                            } else {
                                                phi_22345_ = (_e10578_ == 0u);
                                            }
                                            let _e10582_ = phi_22345_;
                                            let _e10598_ = select(0f, _e790_, (bitcast<f32>((bitcast<u32>(_e790_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e10600_ = select(0f, _e808_, (bitcast<f32>((bitcast<u32>(_e808_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e10602_ = select(0f, _e826_, (bitcast<f32>((bitcast<u32>(_e826_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e10604_ = select(0f, _e844_, (bitcast<f32>((bitcast<u32>(_e844_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            if (_e10598_ != _e10598_) {
                                                phi_33214_ = true;
                                            } else {
                                                phi_33214_ = (0f >= _e10598_);
                                            }
                                            let _e10608_ = phi_33214_;
                                            let _e10609_ = select(_e10598_, 0f, _e10608_);
                                            if (_e10600_ != _e10600_) {
                                                phi_33229_ = true;
                                            } else {
                                                phi_33229_ = (0f >= _e10600_);
                                            }
                                            let _e10613_ = phi_33229_;
                                            let _e10614_ = select(_e10600_, 0f, _e10613_);
                                            if (_e10602_ != _e10602_) {
                                                phi_33244_ = true;
                                            } else {
                                                phi_33244_ = (0f >= _e10602_);
                                            }
                                            let _e10618_ = phi_33244_;
                                            let _e10619_ = select(_e10602_, 0f, _e10618_);
                                            if (_e10604_ != _e10604_) {
                                                phi_33259_ = true;
                                            } else {
                                                phi_33259_ = (0f >= _e10604_);
                                            }
                                            let _e10623_ = phi_33259_;
                                            let _e10624_ = select(_e10604_, 0f, _e10623_);
                                            if (_e10609_ != _e10609_) {
                                                phi_33274_ = true;
                                            } else {
                                                phi_33274_ = (1f <= _e10609_);
                                            }
                                            let _e10628_ = phi_33274_;
                                            if (_e10614_ != _e10614_) {
                                                phi_33289_ = true;
                                            } else {
                                                phi_33289_ = (1f <= _e10614_);
                                            }
                                            let _e10633_ = phi_33289_;
                                            if (_e10619_ != _e10619_) {
                                                phi_33304_ = true;
                                            } else {
                                                phi_33304_ = (1f <= _e10619_);
                                            }
                                            let _e10638_ = phi_33304_;
                                            if (_e10624_ != _e10624_) {
                                                phi_33319_ = true;
                                            } else {
                                                phi_33319_ = (1f <= _e10624_);
                                            }
                                            let _e10643_ = phi_33319_;
                                            let _e10658_ = select(0f, _e934_, (bitcast<f32>((bitcast<u32>(_e934_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e10660_ = select(0f, _e952_, (bitcast<f32>((bitcast<u32>(_e952_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e10662_ = select(0f, _e970_, (bitcast<f32>((bitcast<u32>(_e970_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e10664_ = select(0f, _e988_, (bitcast<f32>((bitcast<u32>(_e988_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            if (_e10658_ != _e10658_) {
                                                phi_33334_ = true;
                                            } else {
                                                phi_33334_ = (-4f >= _e10658_);
                                            }
                                            let _e10668_ = phi_33334_;
                                            let _e10669_ = select(_e10658_, -4f, _e10668_);
                                            if (_e10660_ != _e10660_) {
                                                phi_33349_ = true;
                                            } else {
                                                phi_33349_ = (-4f >= _e10660_);
                                            }
                                            let _e10673_ = phi_33349_;
                                            let _e10674_ = select(_e10660_, -4f, _e10673_);
                                            if (_e10662_ != _e10662_) {
                                                phi_33364_ = true;
                                            } else {
                                                phi_33364_ = (-4f >= _e10662_);
                                            }
                                            let _e10678_ = phi_33364_;
                                            let _e10679_ = select(_e10662_, -4f, _e10678_);
                                            if (_e10664_ != _e10664_) {
                                                phi_33379_ = true;
                                            } else {
                                                phi_33379_ = (-4f >= _e10664_);
                                            }
                                            let _e10683_ = phi_33379_;
                                            let _e10684_ = select(_e10664_, -4f, _e10683_);
                                            if (_e10669_ != _e10669_) {
                                                phi_33394_ = true;
                                            } else {
                                                phi_33394_ = (4f <= _e10669_);
                                            }
                                            let _e10688_ = phi_33394_;
                                            let _e10689_ = select(_e10669_, 4f, _e10688_);
                                            if (_e10674_ != _e10674_) {
                                                phi_33409_ = true;
                                            } else {
                                                phi_33409_ = (4f <= _e10674_);
                                            }
                                            let _e10693_ = phi_33409_;
                                            let _e10694_ = select(_e10674_, 4f, _e10693_);
                                            if (_e10679_ != _e10679_) {
                                                phi_33424_ = true;
                                            } else {
                                                phi_33424_ = (4f <= _e10679_);
                                            }
                                            let _e10698_ = phi_33424_;
                                            let _e10699_ = select(_e10679_, 4f, _e10698_);
                                            if (_e10684_ != _e10684_) {
                                                phi_33439_ = true;
                                            } else {
                                                phi_33439_ = (4f <= _e10684_);
                                            }
                                            let _e10703_ = phi_33439_;
                                            let _e10704_ = select(_e10684_, 4f, _e10703_);
                                            let _e10718_ = select(0f, _e1006_, (bitcast<f32>((bitcast<u32>(_e1006_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e10720_ = select(0f, _e1024_, (bitcast<f32>((bitcast<u32>(_e1024_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e10722_ = select(0f, _e1042_, (bitcast<f32>((bitcast<u32>(_e1042_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e10724_ = select(0f, _e1060_, (bitcast<f32>((bitcast<u32>(_e1060_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            if (_e10718_ != _e10718_) {
                                                phi_33454_ = true;
                                            } else {
                                                phi_33454_ = (-4f >= _e10718_);
                                            }
                                            let _e10728_ = phi_33454_;
                                            let _e10729_ = select(_e10718_, -4f, _e10728_);
                                            if (_e10720_ != _e10720_) {
                                                phi_33469_ = true;
                                            } else {
                                                phi_33469_ = (-4f >= _e10720_);
                                            }
                                            let _e10733_ = phi_33469_;
                                            let _e10734_ = select(_e10720_, -4f, _e10733_);
                                            if (_e10722_ != _e10722_) {
                                                phi_33484_ = true;
                                            } else {
                                                phi_33484_ = (-4f >= _e10722_);
                                            }
                                            let _e10738_ = phi_33484_;
                                            let _e10739_ = select(_e10722_, -4f, _e10738_);
                                            if (_e10724_ != _e10724_) {
                                                phi_33499_ = true;
                                            } else {
                                                phi_33499_ = (-4f >= _e10724_);
                                            }
                                            let _e10743_ = phi_33499_;
                                            let _e10744_ = select(_e10724_, -4f, _e10743_);
                                            if (_e10729_ != _e10729_) {
                                                phi_33514_ = true;
                                            } else {
                                                phi_33514_ = (4f <= _e10729_);
                                            }
                                            let _e10748_ = phi_33514_;
                                            if (_e10734_ != _e10734_) {
                                                phi_33529_ = true;
                                            } else {
                                                phi_33529_ = (4f <= _e10734_);
                                            }
                                            let _e10753_ = phi_33529_;
                                            if (_e10739_ != _e10739_) {
                                                phi_33544_ = true;
                                            } else {
                                                phi_33544_ = (4f <= _e10739_);
                                            }
                                            let _e10758_ = phi_33544_;
                                            if (_e10744_ != _e10744_) {
                                                phi_33559_ = true;
                                            } else {
                                                phi_33559_ = (4f <= _e10744_);
                                            }
                                            let _e10763_ = phi_33559_;
                                            let _e10765_ = (_e10144_ * _e8449_.member.member[0]);
                                            let _e10766_ = (_e10146_ * _e8449_.member.member[1]);
                                            let _e10767_ = (_e10148_ * _e8449_.member.member[2]);
                                            let _e10768_ = (_e10150_ * _e8449_.member.member[3]);
                                            let _e10769_ = (_e10416_ * _e9828_.member.member[0]);
                                            let _e10770_ = (_e10418_ * _e9828_.member.member[1]);
                                            let _e10771_ = (_e10420_ * _e9828_.member.member[2]);
                                            let _e10772_ = (_e10422_ * _e9828_.member.member[3]);
                                            let _e10827_ = (select(_e10729_, 4f, _e10748_) * (1f - select(_e10609_, 1f, _e10628_)));
                                            let _e10828_ = (select(_e10734_, 4f, _e10753_) * (1f - select(_e10614_, 1f, _e10633_)));
                                            let _e10829_ = (select(_e10739_, 4f, _e10758_) * (1f - select(_e10619_, 1f, _e10638_)));
                                            let _e10830_ = (select(_e10744_, 4f, _e10763_) * (1f - select(_e10624_, 1f, _e10643_)));
                                            let _e10839_ = bitcast<u32>((_e10827_ * ((_e10144_ * _e8449_.member_1_.member[0]) + (_e10689_ * (_e10765_ * _e10766_)))));
                                            let _e10840_ = (_e10839_ & 2139095040u);
                                            if (_e10840_ == 2139095040u) {
                                                phi_22802_ = true;
                                            } else {
                                                phi_22802_ = (_e10840_ == 0u);
                                            }
                                            let _e10844_ = phi_22802_;
                                            let _e10847_ = bitcast<u32>((_e10828_ * ((_e10146_ * _e8449_.member_1_.member[1]) + (_e10694_ * (_e10766_ * _e10767_)))));
                                            let _e10848_ = (_e10847_ & 2139095040u);
                                            if (_e10848_ == 2139095040u) {
                                                phi_22819_ = true;
                                            } else {
                                                phi_22819_ = (_e10848_ == 0u);
                                            }
                                            let _e10852_ = phi_22819_;
                                            let _e10855_ = bitcast<u32>((_e10829_ * ((_e10148_ * _e8449_.member_1_.member[2]) + (_e10699_ * (_e10767_ * _e10768_)))));
                                            let _e10856_ = (_e10855_ & 2139095040u);
                                            if (_e10856_ == 2139095040u) {
                                                phi_22836_ = true;
                                            } else {
                                                phi_22836_ = (_e10856_ == 0u);
                                            }
                                            let _e10860_ = phi_22836_;
                                            let _e10863_ = bitcast<u32>((_e10830_ * ((_e10150_ * _e8449_.member_1_.member[3]) + (_e10704_ * (_e10768_ * _e10765_)))));
                                            let _e10864_ = (_e10863_ & 2139095040u);
                                            if (_e10864_ == 2139095040u) {
                                                phi_22853_ = true;
                                            } else {
                                                phi_22853_ = (_e10864_ == 0u);
                                            }
                                            let _e10868_ = phi_22853_;
                                            let _e10871_ = bitcast<u32>((_e10827_ * ((_e10416_ * _e9828_.member_1_.member[0]) + (_e10689_ * (_e10769_ * _e10770_)))));
                                            let _e10872_ = (_e10871_ & 2139095040u);
                                            if (_e10872_ == 2139095040u) {
                                                phi_22873_ = true;
                                            } else {
                                                phi_22873_ = (_e10872_ == 0u);
                                            }
                                            let _e10876_ = phi_22873_;
                                            let _e10879_ = bitcast<u32>((_e10828_ * ((_e10418_ * _e9828_.member_1_.member[1]) + (_e10694_ * (_e10770_ * _e10771_)))));
                                            let _e10880_ = (_e10879_ & 2139095040u);
                                            if (_e10880_ == 2139095040u) {
                                                phi_22890_ = true;
                                            } else {
                                                phi_22890_ = (_e10880_ == 0u);
                                            }
                                            let _e10884_ = phi_22890_;
                                            let _e10887_ = bitcast<u32>((_e10829_ * ((_e10420_ * _e9828_.member_1_.member[2]) + (_e10699_ * (_e10771_ * _e10772_)))));
                                            let _e10888_ = (_e10887_ & 2139095040u);
                                            if (_e10888_ == 2139095040u) {
                                                phi_22907_ = true;
                                            } else {
                                                phi_22907_ = (_e10888_ == 0u);
                                            }
                                            let _e10892_ = phi_22907_;
                                            let _e10895_ = bitcast<u32>((_e10830_ * ((_e10422_ * _e9828_.member_1_.member[3]) + (_e10704_ * (_e10772_ * _e10769_)))));
                                            let _e10896_ = (_e10895_ & 2139095040u);
                                            if (_e10896_ == 2139095040u) {
                                                phi_22924_ = true;
                                            } else {
                                                phi_22924_ = (_e10896_ == 0u);
                                            }
                                            let _e10900_ = phi_22924_;
                                            let _e10903_ = (_e2361_ * 6u);
                                            let _e10908_ = bitcast<u32>(_e6971_.member[0]);
                                            let _e10909_ = (_e10908_ & 2139095040u);
                                            if (_e10909_ == 2139095040u) {
                                                phi_22957_ = true;
                                            } else {
                                                phi_22957_ = (_e10909_ == 0u);
                                            }
                                            let _e10913_ = phi_22957_;
                                            let _e10916_ = bitcast<u32>(_e6971_.member[1]);
                                            let _e10917_ = (_e10916_ & 2139095040u);
                                            if (_e10917_ == 2139095040u) {
                                                phi_22973_ = true;
                                            } else {
                                                phi_22973_ = (_e10917_ == 0u);
                                            }
                                            let _e10921_ = phi_22973_;
                                            let _e10924_ = bitcast<u32>(_e6971_.member[2]);
                                            let _e10925_ = (_e10924_ & 2139095040u);
                                            if (_e10925_ == 2139095040u) {
                                                phi_22989_ = true;
                                            } else {
                                                phi_22989_ = (_e10925_ == 0u);
                                            }
                                            let _e10929_ = phi_22989_;
                                            let _e10932_ = bitcast<u32>(_e6971_.member[3]);
                                            let _e10933_ = (_e10932_ & 2139095040u);
                                            if (_e10933_ == 2139095040u) {
                                                phi_23005_ = true;
                                            } else {
                                                phi_23005_ = (_e10933_ == 0u);
                                            }
                                            let _e10937_ = phi_23005_;
                                            let _e10941_ = (_e10903_ < _e195_);
                                            if _e10941_ {
                                                if _e10941_ {
                                                } else {
                                                    phi_36224_ = true;
                                                    break;
                                                }
                                                feature_outputs.member[_e10903_] = vec4<f32>(bitcast<f32>(select(_e10908_, 0u, _e10913_)), bitcast<f32>(select(_e10916_, 0u, _e10921_)), bitcast<f32>(select(_e10924_, 0u, _e10929_)), bitcast<f32>(select(_e10932_, 0u, _e10937_)));
                                            }
                                            let _e10944_ = (_e10903_ + 1u);
                                            let _e10949_ = bitcast<u32>(_e6969_.member[0]);
                                            let _e10950_ = (_e10949_ & 2139095040u);
                                            if (_e10950_ == 2139095040u) {
                                                phi_23038_ = true;
                                            } else {
                                                phi_23038_ = (_e10950_ == 0u);
                                            }
                                            let _e10954_ = phi_23038_;
                                            let _e10957_ = bitcast<u32>(_e6969_.member[1]);
                                            let _e10958_ = (_e10957_ & 2139095040u);
                                            if (_e10958_ == 2139095040u) {
                                                phi_23054_ = true;
                                            } else {
                                                phi_23054_ = (_e10958_ == 0u);
                                            }
                                            let _e10962_ = phi_23054_;
                                            let _e10965_ = bitcast<u32>(_e6969_.member[2]);
                                            let _e10966_ = (_e10965_ & 2139095040u);
                                            if (_e10966_ == 2139095040u) {
                                                phi_23070_ = true;
                                            } else {
                                                phi_23070_ = (_e10966_ == 0u);
                                            }
                                            let _e10970_ = phi_23070_;
                                            let _e10973_ = bitcast<u32>(_e6969_.member[3]);
                                            let _e10974_ = (_e10973_ & 2139095040u);
                                            if (_e10974_ == 2139095040u) {
                                                phi_23086_ = true;
                                            } else {
                                                phi_23086_ = (_e10974_ == 0u);
                                            }
                                            let _e10978_ = phi_23086_;
                                            let _e10982_ = (_e10944_ < _e195_);
                                            if _e10982_ {
                                                if _e10982_ {
                                                } else {
                                                    phi_36224_ = true;
                                                    break;
                                                }
                                                feature_outputs.member[_e10944_] = vec4<f32>(bitcast<f32>(select(_e10949_, 0u, _e10954_)), bitcast<f32>(select(_e10957_, 0u, _e10962_)), bitcast<f32>(select(_e10965_, 0u, _e10970_)), bitcast<f32>(select(_e10973_, 0u, _e10978_)));
                                            }
                                            let _e10985_ = (_e10903_ + 2u);
                                            let _e10986_ = bitcast<u32>(bitcast<f32>(select(_e10513_, 0u, _e10518_)));
                                            let _e10987_ = (_e10986_ & 2139095040u);
                                            if (_e10987_ == 2139095040u) {
                                                phi_23114_ = true;
                                            } else {
                                                phi_23114_ = (_e10987_ == 0u);
                                            }
                                            let _e10991_ = phi_23114_;
                                            let _e10994_ = bitcast<u32>(bitcast<f32>(select(_e10521_, 0u, _e10526_)));
                                            let _e10995_ = (_e10994_ & 2139095040u);
                                            if (_e10995_ == 2139095040u) {
                                                phi_23130_ = true;
                                            } else {
                                                phi_23130_ = (_e10995_ == 0u);
                                            }
                                            let _e10999_ = phi_23130_;
                                            let _e11002_ = bitcast<u32>(bitcast<f32>(select(_e10529_, 0u, _e10534_)));
                                            let _e11003_ = (_e11002_ & 2139095040u);
                                            if (_e11003_ == 2139095040u) {
                                                phi_23146_ = true;
                                            } else {
                                                phi_23146_ = (_e11003_ == 0u);
                                            }
                                            let _e11007_ = phi_23146_;
                                            let _e11010_ = bitcast<u32>(bitcast<f32>(select(_e10537_, 0u, _e10542_)));
                                            let _e11011_ = (_e11010_ & 2139095040u);
                                            if (_e11011_ == 2139095040u) {
                                                phi_23162_ = true;
                                            } else {
                                                phi_23162_ = (_e11011_ == 0u);
                                            }
                                            let _e11015_ = phi_23162_;
                                            let _e11019_ = (_e10985_ < _e195_);
                                            if _e11019_ {
                                                if _e11019_ {
                                                } else {
                                                    phi_36224_ = true;
                                                    break;
                                                }
                                                feature_outputs.member[_e10985_] = vec4<f32>(bitcast<f32>(select(_e10986_, 0u, _e10991_)), bitcast<f32>(select(_e10994_, 0u, _e10999_)), bitcast<f32>(select(_e11002_, 0u, _e11007_)), bitcast<f32>(select(_e11010_, 0u, _e11015_)));
                                            }
                                            let _e11022_ = (_e10903_ + 3u);
                                            let _e11023_ = bitcast<u32>(bitcast<f32>(select(_e10553_, 0u, _e10558_)));
                                            let _e11024_ = (_e11023_ & 2139095040u);
                                            if (_e11024_ == 2139095040u) {
                                                phi_23190_ = true;
                                            } else {
                                                phi_23190_ = (_e11024_ == 0u);
                                            }
                                            let _e11028_ = phi_23190_;
                                            let _e11031_ = bitcast<u32>(bitcast<f32>(select(_e10561_, 0u, _e10566_)));
                                            let _e11032_ = (_e11031_ & 2139095040u);
                                            if (_e11032_ == 2139095040u) {
                                                phi_23206_ = true;
                                            } else {
                                                phi_23206_ = (_e11032_ == 0u);
                                            }
                                            let _e11036_ = phi_23206_;
                                            let _e11039_ = bitcast<u32>(bitcast<f32>(select(_e10569_, 0u, _e10574_)));
                                            let _e11040_ = (_e11039_ & 2139095040u);
                                            if (_e11040_ == 2139095040u) {
                                                phi_23222_ = true;
                                            } else {
                                                phi_23222_ = (_e11040_ == 0u);
                                            }
                                            let _e11044_ = phi_23222_;
                                            let _e11047_ = bitcast<u32>(bitcast<f32>(select(_e10577_, 0u, _e10582_)));
                                            let _e11048_ = (_e11047_ & 2139095040u);
                                            if (_e11048_ == 2139095040u) {
                                                phi_23238_ = true;
                                            } else {
                                                phi_23238_ = (_e11048_ == 0u);
                                            }
                                            let _e11052_ = phi_23238_;
                                            let _e11056_ = (_e11022_ < _e195_);
                                            if _e11056_ {
                                                if _e11056_ {
                                                } else {
                                                    phi_36224_ = true;
                                                    break;
                                                }
                                                feature_outputs.member[_e11022_] = vec4<f32>(bitcast<f32>(select(_e11023_, 0u, _e11028_)), bitcast<f32>(select(_e11031_, 0u, _e11036_)), bitcast<f32>(select(_e11039_, 0u, _e11044_)), bitcast<f32>(select(_e11047_, 0u, _e11052_)));
                                            }
                                            let _e11059_ = (_e10903_ + 4u);
                                            let _e11060_ = bitcast<u32>(bitcast<f32>(select(_e10839_, 0u, _e10844_)));
                                            let _e11061_ = (_e11060_ & 2139095040u);
                                            if (_e11061_ == 2139095040u) {
                                                phi_23270_ = true;
                                            } else {
                                                phi_23270_ = (_e11061_ == 0u);
                                            }
                                            let _e11065_ = phi_23270_;
                                            let _e11068_ = bitcast<u32>(bitcast<f32>(select(_e10847_, 0u, _e10852_)));
                                            let _e11069_ = (_e11068_ & 2139095040u);
                                            if (_e11069_ == 2139095040u) {
                                                phi_23286_ = true;
                                            } else {
                                                phi_23286_ = (_e11069_ == 0u);
                                            }
                                            let _e11073_ = phi_23286_;
                                            let _e11076_ = bitcast<u32>(bitcast<f32>(select(_e10855_, 0u, _e10860_)));
                                            let _e11077_ = (_e11076_ & 2139095040u);
                                            if (_e11077_ == 2139095040u) {
                                                phi_23302_ = true;
                                            } else {
                                                phi_23302_ = (_e11077_ == 0u);
                                            }
                                            let _e11081_ = phi_23302_;
                                            let _e11084_ = bitcast<u32>(bitcast<f32>(select(_e10863_, 0u, _e10868_)));
                                            let _e11085_ = (_e11084_ & 2139095040u);
                                            if (_e11085_ == 2139095040u) {
                                                phi_23318_ = true;
                                            } else {
                                                phi_23318_ = (_e11085_ == 0u);
                                            }
                                            let _e11089_ = phi_23318_;
                                            let _e11093_ = (_e11059_ < _e195_);
                                            if _e11093_ {
                                                if _e11093_ {
                                                } else {
                                                    phi_36224_ = true;
                                                    break;
                                                }
                                                feature_outputs.member[_e11059_] = vec4<f32>(bitcast<f32>(select(_e11060_, 0u, _e11065_)), bitcast<f32>(select(_e11068_, 0u, _e11073_)), bitcast<f32>(select(_e11076_, 0u, _e11081_)), bitcast<f32>(select(_e11084_, 0u, _e11089_)));
                                            }
                                            let _e11096_ = (_e10903_ + 5u);
                                            let _e11097_ = bitcast<u32>(bitcast<f32>(select(_e10871_, 0u, _e10876_)));
                                            let _e11098_ = (_e11097_ & 2139095040u);
                                            if (_e11098_ == 2139095040u) {
                                                phi_23350_ = true;
                                            } else {
                                                phi_23350_ = (_e11098_ == 0u);
                                            }
                                            let _e11102_ = phi_23350_;
                                            let _e11105_ = bitcast<u32>(bitcast<f32>(select(_e10879_, 0u, _e10884_)));
                                            let _e11106_ = (_e11105_ & 2139095040u);
                                            if (_e11106_ == 2139095040u) {
                                                phi_23366_ = true;
                                            } else {
                                                phi_23366_ = (_e11106_ == 0u);
                                            }
                                            let _e11110_ = phi_23366_;
                                            let _e11113_ = bitcast<u32>(bitcast<f32>(select(_e10887_, 0u, _e10892_)));
                                            let _e11114_ = (_e11113_ & 2139095040u);
                                            if (_e11114_ == 2139095040u) {
                                                phi_23382_ = true;
                                            } else {
                                                phi_23382_ = (_e11114_ == 0u);
                                            }
                                            let _e11118_ = phi_23382_;
                                            let _e11121_ = bitcast<u32>(bitcast<f32>(select(_e10895_, 0u, _e10900_)));
                                            let _e11122_ = (_e11121_ & 2139095040u);
                                            if (_e11122_ == 2139095040u) {
                                                phi_23398_ = true;
                                            } else {
                                                phi_23398_ = (_e11122_ == 0u);
                                            }
                                            let _e11126_ = phi_23398_;
                                            let _e11130_ = (_e11096_ < _e195_);
                                            if _e11130_ {
                                                if _e11130_ {
                                                } else {
                                                    phi_36224_ = true;
                                                    break;
                                                }
                                                feature_outputs.member[_e11096_] = vec4<f32>(bitcast<f32>(select(_e11097_, 0u, _e11102_)), bitcast<f32>(select(_e11105_, 0u, _e11110_)), bitcast<f32>(select(_e11113_, 0u, _e11118_)), bitcast<f32>(select(_e11121_, 0u, _e11126_)));
                                            }
                                            if ((_e197_ + 1u) == _e2356_) {
                                                local_21_ = array<f32, 4>(_e8449_.member_2_.member[0], _e8449_.member_2_.member[1], _e8449_.member_2_.member[2], _e8449_.member_2_.member[3]);
                                                local_22_ = array<f32, 4>(_e9828_.member_2_.member[0], _e9828_.member_2_.member[1], _e9828_.member_2_.member[2], _e9828_.member_2_.member[3]);
                                                phi_23432_ = type_15_(0u, 4u);
                                                loop {
                                                    let _e11146_ = phi_23432_;
                                                    if (_e11146_.member < _e11146_.member_1_) {
                                                        phi_23433_ = type_15_((_e11146_.member + 1u), _e11146_.member_1_);
                                                        phi_23456_ = type_15_(1u, _e11146_.member);
                                                    } else {
                                                        phi_23433_ = _e11146_;
                                                        phi_23456_ = type_15_(0u, u32());
                                                    }
                                                    let _e11159_ = phi_23433_;
                                                    let _e11161_ = phi_23456_;
                                                    let _e11165_ = (bitcast<i32>(_e11161_.member) != 0i);
                                                    if _e11165_ {
                                                        let _e11166_ = (_e11161_.member_1_ < 4u);
                                                        if _e11166_ {
                                                        } else {
                                                            phi_35253_ = true;
                                                            break;
                                                        }
                                                        let _e11168_ = local_21_[_e11161_.member_1_];
                                                        let _e11169_ = (24u + _e11161_.member_1_);
                                                        if (_e11169_ < 256u) {
                                                        } else {
                                                            phi_35253_ = true;
                                                            break;
                                                        }
                                                        aux_scratch[_e11169_] = _e11168_;
                                                        if _e11166_ {
                                                        } else {
                                                            phi_35253_ = true;
                                                            break;
                                                        }
                                                        let _e11173_ = local_22_[_e11161_.member_1_];
                                                        let _e11174_ = (28u + _e11161_.member_1_);
                                                        if (_e11174_ < 256u) {
                                                        } else {
                                                            phi_35253_ = true;
                                                            break;
                                                        }
                                                        aux_scratch[_e11174_] = _e11173_;
                                                    }
                                                    phi_23432_ = _e11159_;
                                                    phi_35253_ = _e7048_;
                                                    if !(_e11165_) {
                                                        break;
                                                    }
                                                }
                                                let _e11179_ = phi_35253_;
                                                phi_36224_ = _e11179_;
                                                if _e11179_ {
                                                    break;
                                                }
                                                phi_36229_ = _e11179_;
                                            } else {
                                                phi_36229_ = _e7048_;
                                            }
                                            let _e11181_ = phi_36229_;
                                            phi_36228_ = _e11181_;
                                        } else {
                                            phi_36228_ = _e6955_;
                                        }
                                        let _e11183_ = phi_36228_;
                                        phi_36227_ = _e11183_;
                                    } else {
                                        phi_36227_ = _e6955_;
                                    }
                                    let _e11185_ = phi_36227_;
                                    workgroupBarrier();
                                    phi_36226_ = _e11185_;
                                } else {
                                    phi_36226_ = _e2327_;
                                }
                                let _e11187_ = phi_36226_;
                                phi_36225_ = _e11187_;
                            } else {
                                phi_36225_ = _e2327_;
                            }
                            let _e11189_ = phi_36225_;
                            phi_34010_ = _e11189_;
                            phi_5322_ = _e2342_;
                            phi_36224_ = _e11189_;
                            if !(_e2348_) {
                                break;
                            }
                        }
                        let _e11192_ = phi_36224_;
                        phi_36230_ = _e11192_;
                        if _e11192_ {
                            break;
                        }
                        phi_36231_ = _e11192_;
                    } else {
                        phi_36231_ = _e1756_;
                    }
                    let _e11194_ = phi_36231_;
                    phi_34013_ = _e11194_;
                    phi_3985_ = _e1771_;
                    phi_36230_ = _e11194_;
                    if !(_e1777_) {
                        break;
                    }
                }
                let _e11197_ = phi_36230_;
                if _e11197_ {
                    break;
                }
            }
            break;
        }
    }
    return;
}

@compute @workgroup_size(256, 1, 1) 
fn fused_core_scan_256(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(num_workgroups) num_wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    wg_id_1_ = wg_id;
    num_wg_1_ = num_wg;
    lid_1_ = lid;
    function_();
    return;
}
