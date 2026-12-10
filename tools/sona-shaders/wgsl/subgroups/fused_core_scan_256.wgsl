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
    var phi_33136_: bool;
    var phi_33555_: bool;
    var phi_33554_: bool;
    var phi_3905_: bool;
    var phi_33553_: bool;
    var phi_3907_: bool;
    var phi_3911_: bool;
    var phi_3912_: bool;
    var phi_33552_: bool;
    var phi_3913_: bool;
    var phi_3916_: bool;
    var phi_3917_: bool;
    var phi_3918_: bool;
    var phi_3928_: bool;
    var phi_3935_: type_15_;
    var phi_3936_: type_15_;
    var phi_3959_: type_15_;
    var phi_33547_: bool;
    var phi_33588_: bool;
    var phi_33585_: bool;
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
    var phi_33582_: bool;
    var phi_5322_: type_15_;
    var phi_5323_: type_15_;
    var phi_5346_: type_15_;
    var phi_5361_: u32;
    var phi_5390_: vec4<f32>;
    var phi_5403_: vec4<f32>;
    var phi_5404_: vec4<f32>;
    var phi_5405_: vec4<f32>;
    var phi_33577_: bool;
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
    var phi_33556_: bool;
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
    var phi_23606_: bool;
    var phi_23666_: bool;
    var phi_23726_: bool;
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
    var phi_33708_: bool;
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
    var phi_33745_: bool;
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
    var phi_33760_: bool;
    var phi_33759_: bool;
    var phi_33758_: bool;
    var phi_33825_: bool;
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
    var phi_23786_: bool;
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
    var phi_23801_: bool;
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
    var phi_33799_: bool;
    var local_24_: type_29_;
    var local_25_: type_29_;
    var phi_9713_: u32;
    var phi_9734_: f32;
    var phi_9748_: bool;
    var phi_9779_: bool;
    var phi_9806_: bool;
    var phi_33905_: bool;
    var phi_33904_: bool;
    var phi_33903_: bool;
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
    var phi_23816_: bool;
    var phi_23876_: bool;
    var phi_23936_: bool;
    var phi_23996_: bool;
    var phi_24056_: bool;
    var phi_24116_: bool;
    var phi_24176_: bool;
    var phi_24236_: bool;
    var phi_17436_: bool;
    var phi_16920_: f32;
    var phi_33917_: bool;
    var local_26_: f32;
    var phi_17494_: bool;
    var phi_34512_: bool;
    var phi_34511_: bool;
    var phi_34050_: bool;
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
    var phi_34022_: bool;
    var phi_10969_: type_15_;
    var phi_10972_: f32;
    var phi_10974_: bool;
    var phi_10970_: type_15_;
    var phi_10997_: type_15_;
    var phi_11020_: f32;
    var phi_11048_: bool;
    var phi_24296_: bool;
    var phi_24356_: bool;
    var phi_24416_: bool;
    var phi_24476_: bool;
    var phi_24536_: bool;
    var phi_24596_: bool;
    var phi_24656_: bool;
    var phi_24716_: bool;
    var phi_11497_: bool;
    var phi_11545_: bool;
    var phi_11561_: bool;
    var phi_11577_: bool;
    var phi_11594_: bool;
    var phi_24776_: bool;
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
    var phi_24806_: bool;
    var phi_12148_: bool;
    var phi_24866_: bool;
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
    var phi_34013_: bool;
    var phi_12269_: type_29_;
    var phi_12297_: u32;
    var phi_12300_: type_29_;
    var phi_12340_: type_29_;
    var phi_12298_: u32;
    var phi_12301_: type_29_;
    var phi_34197_: bool;
    var local_27_: type_29_;
    var local_28_: type_29_;
    var phi_12376_: u32;
    var phi_34212_: bool;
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
    var phi_24926_: bool;
    var phi_24986_: bool;
    var phi_25046_: bool;
    var phi_25106_: bool;
    var phi_25166_: bool;
    var phi_25226_: bool;
    var phi_25286_: bool;
    var phi_25346_: bool;
    var phi_13087_: bool;
    var phi_25436_: bool;
    var phi_13694_: bool;
    var phi_25496_: bool;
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
    var phi_34203_: bool;
    var phi_13812_: bool;
    var phi_13830_: bool;
    var phi_34304_: bool;
    var phi_13832_: f32;
    var phi_13833_: f32;
    var phi_13834_: bool;
    var phi_13835_: bool;
    var phi_34303_: bool;
    var phi_12402_: f32;
    var phi_12404_: f32;
    var phi_12406_: bool;
    var phi_12408_: bool;
    var phi_34302_: bool;
    var phi_34311_: bool;
    var phi_13836_: f32;
    var phi_13837_: bool;
    var phi_34310_: bool;
    var phi_13838_: f32;
    var phi_13839_: bool;
    var phi_34309_: bool;
    var phi_10973_: f32;
    var phi_10975_: bool;
    var phi_34308_: bool;
    var phi_13853_: f32;
    var local_29_: f32;
    var phi_13881_: bool;
    var phi_25556_: bool;
    var phi_25616_: bool;
    var phi_25676_: bool;
    var phi_25736_: bool;
    var phi_25796_: bool;
    var phi_25856_: bool;
    var phi_25916_: bool;
    var phi_25976_: bool;
    var phi_14330_: bool;
    var phi_14378_: bool;
    var phi_14394_: bool;
    var phi_14410_: bool;
    var phi_14427_: bool;
    var phi_26036_: bool;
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
    var phi_26066_: bool;
    var phi_14980_: bool;
    var phi_26126_: bool;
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
    var phi_34312_: bool;
    var phi_15794_: bool;
    var phi_15825_: bool;
    var phi_15121_: u32;
    var phi_15131_: type_15_;
    var phi_15134_: f32;
    var phi_15132_: type_15_;
    var phi_15157_: type_15_;
    var phi_15202_: bool;
    var phi_26186_: bool;
    var phi_26246_: bool;
    var phi_26306_: bool;
    var phi_26366_: bool;
    var phi_26426_: bool;
    var phi_26486_: bool;
    var phi_26546_: bool;
    var phi_26606_: bool;
    var phi_15651_: bool;
    var phi_15135_: f32;
    var phi_34440_: bool;
    var local_33_: f32;
    var phi_15709_: bool;
    var phi_34503_: bool;
    var phi_34494_: bool;
    var phi_34493_: bool;
    var phi_34492_: bool;
    var phi_34491_: bool;
    var phi_34510_: bool;
    var phi_17531_: type_15_;
    var phi_17532_: type_15_;
    var phi_17555_: type_15_;
    var phi_34506_: bool;
    var phi_26666_: bool;
    var phi_26681_: bool;
    var phi_26696_: bool;
    var phi_26711_: bool;
    var phi_26726_: bool;
    var phi_26741_: bool;
    var phi_26756_: bool;
    var phi_26771_: bool;
    var phi_26786_: bool;
    var phi_26801_: bool;
    var phi_26816_: bool;
    var phi_26831_: bool;
    var phi_26846_: bool;
    var phi_26861_: bool;
    var phi_26876_: bool;
    var phi_26891_: bool;
    var phi_26906_: bool;
    var phi_26921_: bool;
    var phi_26936_: bool;
    var phi_26951_: bool;
    var phi_26966_: bool;
    var phi_26981_: bool;
    var phi_26996_: bool;
    var phi_27011_: bool;
    var phi_17875_: bool;
    var phi_17892_: bool;
    var phi_17909_: bool;
    var phi_17926_: bool;
    var phi_27026_: bool;
    var phi_27041_: bool;
    var phi_27056_: bool;
    var phi_27071_: bool;
    var phi_27086_: bool;
    var phi_27101_: bool;
    var phi_27116_: bool;
    var phi_27131_: bool;
    var phi_27146_: bool;
    var phi_27161_: bool;
    var phi_27176_: bool;
    var phi_27191_: bool;
    var phi_27206_: bool;
    var phi_27221_: bool;
    var phi_27236_: bool;
    var phi_27251_: bool;
    var phi_27266_: bool;
    var phi_27281_: bool;
    var phi_27296_: bool;
    var phi_27311_: bool;
    var phi_27326_: bool;
    var phi_27341_: bool;
    var phi_27356_: bool;
    var phi_27371_: bool;
    var phi_27386_: bool;
    var phi_27401_: bool;
    var phi_27416_: bool;
    var phi_27431_: bool;
    var phi_27446_: bool;
    var phi_27461_: bool;
    var phi_27476_: bool;
    var phi_27491_: bool;
    var phi_27506_: bool;
    var phi_27521_: bool;
    var phi_27536_: bool;
    var phi_27551_: bool;
    var phi_27566_: bool;
    var phi_27581_: bool;
    var phi_27596_: bool;
    var phi_27611_: bool;
    var phi_27626_: bool;
    var phi_27641_: bool;
    var phi_27656_: bool;
    var phi_27671_: bool;
    var phi_27686_: bool;
    var phi_27701_: bool;
    var phi_27716_: bool;
    var phi_27731_: bool;
    var phi_27746_: bool;
    var phi_27761_: bool;
    var phi_27776_: bool;
    var phi_27791_: bool;
    var phi_18210_: bool;
    var phi_18227_: bool;
    var phi_18244_: bool;
    var phi_18261_: bool;
    var phi_27806_: bool;
    var phi_27821_: bool;
    var phi_27836_: bool;
    var phi_27851_: bool;
    var phi_27866_: bool;
    var phi_27881_: bool;
    var phi_27896_: bool;
    var phi_27911_: bool;
    var phi_27926_: bool;
    var phi_27941_: bool;
    var phi_27956_: bool;
    var phi_27971_: bool;
    var phi_27986_: bool;
    var phi_28001_: bool;
    var phi_28016_: bool;
    var phi_28031_: bool;
    var phi_28046_: bool;
    var phi_28061_: bool;
    var phi_28076_: bool;
    var phi_28091_: bool;
    var phi_28106_: bool;
    var phi_28121_: bool;
    var phi_28136_: bool;
    var phi_28151_: bool;
    var phi_28166_: bool;
    var phi_28181_: bool;
    var phi_28196_: bool;
    var phi_28211_: bool;
    var phi_28226_: bool;
    var phi_28241_: bool;
    var phi_28256_: bool;
    var phi_28271_: bool;
    var phi_28286_: bool;
    var phi_28301_: bool;
    var phi_28316_: bool;
    var phi_28331_: bool;
    var phi_28346_: bool;
    var phi_28361_: bool;
    var phi_28376_: bool;
    var phi_28391_: bool;
    var phi_28406_: bool;
    var phi_28421_: bool;
    var phi_28436_: bool;
    var phi_28451_: bool;
    var phi_18559_: type_15_;
    var phi_18560_: type_15_;
    var phi_18583_: type_15_;
    var phi_34515_: bool;
    var phi_34820_: bool;
    var phi_18622_: type_32_;
    var phi_18623_: type_32_;
    var phi_18624_: type_32_;
    var phi_18625_: type_32_;
    var phi_18626_: type_32_;
    var phi_18627_: type_32_;
    var phi_18628_: type_32_;
    var phi_18629_: type_32_;
    var phi_34819_: bool;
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
    var phi_34815_: bool;
    var phi_18651_: type_15_;
    var phi_18652_: type_15_;
    var phi_18675_: type_15_;
    var phi_34821_: bool;
    var phi_35739_: bool;
    var phi_28466_: bool;
    var phi_28481_: bool;
    var phi_28496_: bool;
    var phi_28511_: bool;
    var phi_28526_: bool;
    var phi_28541_: bool;
    var phi_28556_: bool;
    var phi_28571_: bool;
    var phi_28586_: bool;
    var phi_28601_: bool;
    var phi_28616_: bool;
    var phi_28631_: bool;
    var phi_28646_: bool;
    var phi_28661_: bool;
    var phi_28676_: bool;
    var phi_28691_: bool;
    var phi_28706_: bool;
    var phi_28721_: bool;
    var phi_28736_: bool;
    var phi_28751_: bool;
    var phi_28766_: bool;
    var phi_28781_: bool;
    var phi_28796_: bool;
    var phi_28811_: bool;
    var phi_28826_: bool;
    var phi_28841_: bool;
    var phi_28856_: bool;
    var phi_28871_: bool;
    var phi_28886_: bool;
    var phi_28901_: bool;
    var phi_28916_: bool;
    var phi_28931_: bool;
    var phi_28946_: bool;
    var phi_28961_: bool;
    var phi_28976_: bool;
    var phi_28991_: bool;
    var phi_29006_: bool;
    var phi_29021_: bool;
    var phi_29036_: bool;
    var phi_29051_: bool;
    var phi_29066_: bool;
    var phi_29081_: bool;
    var phi_29096_: bool;
    var phi_29111_: bool;
    var phi_29126_: bool;
    var phi_29141_: bool;
    var phi_29156_: bool;
    var phi_29171_: bool;
    var phi_29186_: bool;
    var phi_29201_: bool;
    var phi_29216_: bool;
    var phi_29231_: bool;
    var phi_19492_: bool;
    var phi_19494_: bool;
    var phi_19495_: bool;
    var phi_19496_: bool;
    var phi_19497_: bool;
    var phi_29246_: bool;
    var phi_29261_: bool;
    var phi_29276_: bool;
    var phi_29291_: bool;
    var phi_29306_: bool;
    var phi_29321_: bool;
    var phi_29336_: bool;
    var phi_29351_: bool;
    var phi_29366_: bool;
    var phi_29381_: bool;
    var phi_29396_: bool;
    var phi_29411_: bool;
    var phi_29426_: bool;
    var phi_29441_: bool;
    var phi_29456_: bool;
    var phi_29471_: bool;
    var phi_29486_: bool;
    var phi_29501_: bool;
    var phi_29516_: bool;
    var phi_29531_: bool;
    var phi_29546_: bool;
    var phi_29561_: bool;
    var phi_29576_: bool;
    var phi_29591_: bool;
    var phi_29606_: bool;
    var phi_29621_: bool;
    var phi_29636_: bool;
    var phi_29651_: bool;
    var phi_29666_: bool;
    var phi_29681_: bool;
    var phi_29696_: bool;
    var phi_29711_: bool;
    var phi_29726_: bool;
    var phi_29741_: bool;
    var phi_29756_: bool;
    var phi_29771_: bool;
    var phi_29786_: bool;
    var phi_29801_: bool;
    var phi_29816_: bool;
    var phi_29831_: bool;
    var phi_29846_: bool;
    var phi_29861_: bool;
    var phi_29876_: bool;
    var phi_29891_: bool;
    var phi_29906_: bool;
    var phi_29921_: bool;
    var phi_29936_: bool;
    var phi_29951_: bool;
    var phi_29966_: bool;
    var phi_29981_: bool;
    var phi_29996_: bool;
    var phi_30011_: bool;
    var phi_30026_: bool;
    var phi_30041_: bool;
    var phi_30056_: bool;
    var phi_30071_: bool;
    var phi_19933_: bool;
    var phi_19935_: bool;
    var phi_19936_: bool;
    var phi_19937_: bool;
    var phi_19938_: bool;
    var phi_30086_: bool;
    var phi_30101_: bool;
    var phi_30116_: bool;
    var phi_30131_: bool;
    var phi_20175_: type_32_;
    var phi_20211_: type_33_;
    var phi_30146_: bool;
    var phi_30161_: bool;
    var phi_30176_: bool;
    var phi_30191_: bool;
    var phi_30206_: bool;
    var phi_30221_: bool;
    var phi_30236_: bool;
    var phi_30251_: bool;
    var phi_30266_: bool;
    var phi_30281_: bool;
    var phi_30296_: bool;
    var phi_30311_: bool;
    var phi_30326_: bool;
    var phi_30341_: bool;
    var phi_30356_: bool;
    var phi_30371_: bool;
    var phi_30386_: bool;
    var phi_30401_: bool;
    var phi_30416_: bool;
    var phi_30431_: bool;
    var phi_30446_: bool;
    var phi_30461_: bool;
    var phi_30476_: bool;
    var phi_30491_: bool;
    var phi_30506_: bool;
    var phi_30521_: bool;
    var phi_30536_: bool;
    var phi_30551_: bool;
    var phi_30566_: bool;
    var phi_30581_: bool;
    var phi_30596_: bool;
    var phi_30611_: bool;
    var phi_30626_: bool;
    var phi_30641_: bool;
    var phi_30656_: bool;
    var phi_30671_: bool;
    var phi_30686_: bool;
    var phi_30701_: bool;
    var phi_30716_: bool;
    var phi_30731_: bool;
    var phi_30746_: bool;
    var phi_30761_: bool;
    var phi_30776_: bool;
    var phi_30791_: bool;
    var phi_30806_: bool;
    var phi_30821_: bool;
    var phi_30836_: bool;
    var phi_30851_: bool;
    var phi_30866_: bool;
    var phi_30881_: bool;
    var phi_30896_: bool;
    var phi_30911_: bool;
    var phi_20930_: bool;
    var phi_20932_: bool;
    var phi_20933_: bool;
    var phi_20934_: bool;
    var phi_20935_: bool;
    var phi_30926_: bool;
    var phi_30941_: bool;
    var phi_30956_: bool;
    var phi_30971_: bool;
    var phi_30986_: bool;
    var phi_31001_: bool;
    var phi_31016_: bool;
    var phi_31031_: bool;
    var phi_31046_: bool;
    var phi_31061_: bool;
    var phi_31076_: bool;
    var phi_31091_: bool;
    var phi_31106_: bool;
    var phi_31121_: bool;
    var phi_31136_: bool;
    var phi_31151_: bool;
    var phi_31166_: bool;
    var phi_31181_: bool;
    var phi_31196_: bool;
    var phi_31211_: bool;
    var phi_31226_: bool;
    var phi_31241_: bool;
    var phi_31256_: bool;
    var phi_31271_: bool;
    var phi_31286_: bool;
    var phi_31301_: bool;
    var phi_31316_: bool;
    var phi_31331_: bool;
    var phi_31346_: bool;
    var phi_31361_: bool;
    var phi_31376_: bool;
    var phi_31391_: bool;
    var phi_31406_: bool;
    var phi_31421_: bool;
    var phi_31436_: bool;
    var phi_31451_: bool;
    var phi_31466_: bool;
    var phi_31481_: bool;
    var phi_31496_: bool;
    var phi_31511_: bool;
    var phi_31526_: bool;
    var phi_31541_: bool;
    var phi_31556_: bool;
    var phi_31571_: bool;
    var phi_31586_: bool;
    var phi_31601_: bool;
    var phi_31616_: bool;
    var phi_31631_: bool;
    var phi_31646_: bool;
    var phi_31661_: bool;
    var phi_31676_: bool;
    var phi_31691_: bool;
    var phi_31706_: bool;
    var phi_31721_: bool;
    var phi_31736_: bool;
    var phi_31751_: bool;
    var phi_21371_: bool;
    var phi_21373_: bool;
    var phi_21374_: bool;
    var phi_21375_: bool;
    var phi_21376_: bool;
    var phi_31766_: bool;
    var phi_31781_: bool;
    var phi_31796_: bool;
    var phi_31811_: bool;
    var phi_21613_: type_32_;
    var phi_21649_: type_33_;
    var phi_31826_: bool;
    var phi_31841_: bool;
    var phi_31856_: bool;
    var phi_31871_: bool;
    var phi_31886_: bool;
    var phi_31901_: bool;
    var phi_31916_: bool;
    var phi_31931_: bool;
    var phi_31946_: bool;
    var phi_31961_: bool;
    var phi_31976_: bool;
    var phi_31991_: bool;
    var phi_32006_: bool;
    var phi_32021_: bool;
    var phi_32036_: bool;
    var phi_32051_: bool;
    var phi_21754_: bool;
    var phi_21771_: bool;
    var phi_21788_: bool;
    var phi_21805_: bool;
    var phi_32066_: bool;
    var phi_32081_: bool;
    var phi_32096_: bool;
    var phi_32111_: bool;
    var phi_32126_: bool;
    var phi_32141_: bool;
    var phi_32156_: bool;
    var phi_32171_: bool;
    var phi_32186_: bool;
    var phi_32201_: bool;
    var phi_32216_: bool;
    var phi_32231_: bool;
    var phi_32246_: bool;
    var phi_32261_: bool;
    var phi_32276_: bool;
    var phi_32291_: bool;
    var phi_32306_: bool;
    var phi_32321_: bool;
    var phi_32336_: bool;
    var phi_32351_: bool;
    var phi_32366_: bool;
    var phi_32381_: bool;
    var phi_32396_: bool;
    var phi_32411_: bool;
    var phi_32426_: bool;
    var phi_32441_: bool;
    var phi_32456_: bool;
    var phi_32471_: bool;
    var phi_32486_: bool;
    var phi_32501_: bool;
    var phi_32516_: bool;
    var phi_32531_: bool;
    var phi_22024_: bool;
    var phi_22041_: bool;
    var phi_22058_: bool;
    var phi_22075_: bool;
    var phi_32546_: bool;
    var phi_32561_: bool;
    var phi_32576_: bool;
    var phi_32591_: bool;
    var phi_32606_: bool;
    var phi_32621_: bool;
    var phi_32636_: bool;
    var phi_32651_: bool;
    var phi_32666_: bool;
    var phi_32681_: bool;
    var phi_32696_: bool;
    var phi_32711_: bool;
    var phi_32726_: bool;
    var phi_32741_: bool;
    var phi_32756_: bool;
    var phi_32771_: bool;
    var phi_22277_: bool;
    var phi_22293_: bool;
    var phi_22309_: bool;
    var phi_22325_: bool;
    var phi_22349_: bool;
    var phi_22365_: bool;
    var phi_22381_: bool;
    var phi_22397_: bool;
    var phi_32786_: bool;
    var phi_32801_: bool;
    var phi_32816_: bool;
    var phi_32831_: bool;
    var phi_32846_: bool;
    var phi_32861_: bool;
    var phi_32876_: bool;
    var phi_32891_: bool;
    var phi_32906_: bool;
    var phi_32921_: bool;
    var phi_32936_: bool;
    var phi_32951_: bool;
    var phi_32966_: bool;
    var phi_32981_: bool;
    var phi_32996_: bool;
    var phi_33011_: bool;
    var phi_33026_: bool;
    var phi_33041_: bool;
    var phi_33056_: bool;
    var phi_33071_: bool;
    var phi_33086_: bool;
    var phi_33101_: bool;
    var phi_33116_: bool;
    var phi_33131_: bool;
    var phi_22854_: bool;
    var phi_22871_: bool;
    var phi_22888_: bool;
    var phi_22905_: bool;
    var phi_22925_: bool;
    var phi_22942_: bool;
    var phi_22959_: bool;
    var phi_22976_: bool;
    var phi_23009_: bool;
    var phi_23025_: bool;
    var phi_23041_: bool;
    var phi_23057_: bool;
    var phi_23090_: bool;
    var phi_23106_: bool;
    var phi_23122_: bool;
    var phi_23138_: bool;
    var phi_23166_: bool;
    var phi_23182_: bool;
    var phi_23198_: bool;
    var phi_23214_: bool;
    var phi_23242_: bool;
    var phi_23258_: bool;
    var phi_23274_: bool;
    var phi_23290_: bool;
    var phi_23322_: bool;
    var phi_23338_: bool;
    var phi_23354_: bool;
    var phi_23370_: bool;
    var phi_23402_: bool;
    var phi_23418_: bool;
    var phi_23434_: bool;
    var phi_23450_: bool;
    var phi_23484_: type_15_;
    var phi_23485_: type_15_;
    var phi_23508_: type_15_;
    var phi_34825_: bool;
    var phi_35753_: bool;
    var phi_35752_: bool;
    var phi_35751_: bool;
    var phi_35750_: bool;
    var phi_35749_: bool;
    var phi_35748_: bool;
    var phi_35755_: bool;
    var phi_35754_: bool;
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
                            let _e11291_ = local_34_;
                            phi_399_ = _e11291_;
                            phi_401_ = _e269_;
                            let _e11295_ = local_35_;
                            phi_403_ = _e11295_;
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
                                            phi_33136_ = true;
                                            break;
                                        }
                                        let _e1629_ = local[_e1622_.member_1_];
                                        if (_e1622_.member_1_ < 256u) {
                                        } else {
                                            phi_33136_ = true;
                                            break;
                                        }
                                        aux_scratch[_e1622_.member_1_] = _e1629_;
                                        if _e1627_ {
                                        } else {
                                            phi_33136_ = true;
                                            break;
                                        }
                                        let _e1633_ = local_2_[_e1622_.member_1_];
                                        let _e1634_ = (4u + _e1622_.member_1_);
                                        if (_e1634_ < 256u) {
                                        } else {
                                            phi_33136_ = true;
                                            break;
                                        }
                                        aux_scratch[_e1634_] = _e1633_;
                                        if _e1627_ {
                                        } else {
                                            phi_33136_ = true;
                                            break;
                                        }
                                        let _e1638_ = local_1_[_e1622_.member_1_];
                                        let _e1639_ = (8u + _e1622_.member_1_);
                                        if (_e1639_ < 256u) {
                                        } else {
                                            phi_33136_ = true;
                                            break;
                                        }
                                        aux_scratch[_e1639_] = _e1638_;
                                        if _e1627_ {
                                        } else {
                                            phi_33136_ = true;
                                            break;
                                        }
                                        let _e1643_ = local_3_[_e1622_.member_1_];
                                        let _e1644_ = (12u + _e1622_.member_1_);
                                        if (_e1644_ < 256u) {
                                        } else {
                                            phi_33136_ = true;
                                            break;
                                        }
                                        aux_scratch[_e1644_] = _e1643_;
                                        if _e1627_ {
                                        } else {
                                            phi_33136_ = true;
                                            break;
                                        }
                                        let _e1648_ = local_4_[_e1622_.member_1_];
                                        let _e1649_ = (16u + _e1622_.member_1_);
                                        if (_e1649_ < 256u) {
                                        } else {
                                            phi_33136_ = true;
                                            break;
                                        }
                                        aux_scratch[_e1649_] = _e1648_;
                                        if _e1627_ {
                                        } else {
                                            phi_33136_ = true;
                                            break;
                                        }
                                        let _e1653_ = local_5_[_e1622_.member_1_];
                                        let _e1654_ = (20u + _e1622_.member_1_);
                                        if (_e1654_ < 256u) {
                                        } else {
                                            phi_33136_ = true;
                                            break;
                                        }
                                        aux_scratch[_e1654_] = _e1653_;
                                        if _e1627_ {
                                        } else {
                                            phi_33136_ = true;
                                            break;
                                        }
                                        let _e1658_ = local_6_[_e1622_.member_1_];
                                        let _e1659_ = (24u + _e1622_.member_1_);
                                        if (_e1659_ < 256u) {
                                        } else {
                                            phi_33136_ = true;
                                            break;
                                        }
                                        aux_scratch[_e1659_] = _e1658_;
                                        if _e1627_ {
                                        } else {
                                            phi_33136_ = true;
                                            break;
                                        }
                                        let _e1663_ = local_7_[_e1622_.member_1_];
                                        let _e1664_ = (28u + _e1622_.member_1_);
                                        if (_e1664_ < 256u) {
                                        } else {
                                            phi_33136_ = true;
                                            break;
                                        }
                                        aux_scratch[_e1664_] = _e1663_;
                                        if _e1627_ {
                                        } else {
                                            phi_33136_ = true;
                                            break;
                                        }
                                        let _e1668_ = local_8_[_e1622_.member_1_];
                                        let _e1669_ = (32u + _e1622_.member_1_);
                                        if (_e1669_ < 256u) {
                                        } else {
                                            phi_33136_ = true;
                                            break;
                                        }
                                        aux_scratch[_e1669_] = _e1668_;
                                        if _e1627_ {
                                        } else {
                                            phi_33136_ = true;
                                            break;
                                        }
                                        let _e1673_ = local_10_[_e1622_.member_1_];
                                        let _e1674_ = (36u + _e1622_.member_1_);
                                        if (_e1674_ < 256u) {
                                        } else {
                                            phi_33136_ = true;
                                            break;
                                        }
                                        aux_scratch[_e1674_] = _e1673_;
                                        if _e1627_ {
                                        } else {
                                            phi_33136_ = true;
                                            break;
                                        }
                                        let _e1678_ = local_9_[_e1622_.member_1_];
                                        let _e1679_ = (40u + _e1622_.member_1_);
                                        if (_e1679_ < 256u) {
                                        } else {
                                            phi_33136_ = true;
                                            break;
                                        }
                                        aux_scratch[_e1679_] = _e1678_;
                                        if _e1627_ {
                                        } else {
                                            phi_33136_ = true;
                                            break;
                                        }
                                        let _e1683_ = local_11_[_e1622_.member_1_];
                                        let _e1684_ = (44u + _e1622_.member_1_);
                                        if (_e1684_ < 256u) {
                                        } else {
                                            phi_33136_ = true;
                                            break;
                                        }
                                        aux_scratch[_e1684_] = _e1683_;
                                    }
                                    phi_3705_ = _e1620_;
                                    phi_33136_ = false;
                                    if !(_e1626_) {
                                        break;
                                    }
                                }
                                let _e1689_ = phi_33136_;
                                if _e1689_ {
                                    break;
                                }
                                phi_33555_ = _e1689_;
                            } else {
                                phi_33555_ = false;
                            }
                            let _e1691_ = phi_33555_;
                            phi_33554_ = _e1691_;
                            phi_3905_ = select(true, false, _e1066_);
                        } else {
                            phi_33554_ = false;
                            phi_3905_ = false;
                        }
                        let _e1694_ = phi_33554_;
                        let _e1696_ = phi_3905_;
                        phi_33553_ = _e1694_;
                        phi_3907_ = _e1066_;
                        phi_3911_ = _e1696_;
                        phi_3912_ = select(false, _e1066_, _e1067_);
                    } else {
                        phi_33553_ = false;
                        phi_3907_ = bool();
                        phi_3911_ = false;
                        phi_3912_ = false;
                    }
                    let _e1699_ = phi_33553_;
                    let _e1701_ = phi_3907_;
                    let _e1703_ = phi_3911_;
                    let _e1705_ = phi_3912_;
                    phi_33552_ = _e1699_;
                    phi_3913_ = _e1701_;
                    phi_3916_ = select(true, false, _e1065_);
                    phi_3917_ = _e1703_;
                    phi_3918_ = _e1705_;
                } else {
                    phi_33552_ = false;
                    phi_3913_ = bool();
                    phi_3916_ = true;
                    phi_3917_ = false;
                    phi_3918_ = false;
                }
                let _e1708_ = phi_33552_;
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
                                phi_33547_ = true;
                                break;
                            }
                            aux_scratch[_e1738_.member_1_] = 0f;
                        }
                        phi_3935_ = _e1736_;
                        phi_33547_ = _e1708_;
                        if !(_e1742_) {
                            break;
                        }
                    }
                    let _e1747_ = phi_33547_;
                    if _e1747_ {
                        break;
                    }
                    phi_33588_ = _e1747_;
                } else {
                    phi_33588_ = _e1708_;
                }
                let _e1749_ = phi_33588_;
                workgroupBarrier();
                phi_33585_ = _e1749_;
                phi_3985_ = type_15_(_e330_, _e332_);
                loop {
                    let _e1756_ = phi_33585_;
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
                                        phi_35754_ = true;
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
                                        phi_35754_ = true;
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
                                        phi_35754_ = true;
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
                                        phi_35754_ = true;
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
                                        phi_35754_ = true;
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
                                        phi_35754_ = true;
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
                                        phi_35754_ = true;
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
                                        phi_35754_ = true;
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
                                        phi_35754_ = true;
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
                                        phi_35754_ = true;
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
                                        phi_35754_ = true;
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
                                        phi_35754_ = true;
                                        break;
                                    }
                                    tile_checkpoints.member[_e2281_] = vec4<f32>(bitcast<f32>(select(_e2290_, 0u, _e2295_)), bitcast<f32>(select(_e2298_, 0u, _e2303_)), bitcast<f32>(select(_e2306_, 0u, _e2311_)), bitcast<f32>(select(_e2314_, 0u, _e2319_)));
                                }
                            }
                        }
                        workgroupBarrier();
                        phi_33582_ = _e1756_;
                        phi_5322_ = type_15_(0u, 2u);
                        loop {
                            let _e2327_ = phi_33582_;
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
                                                phi_35748_ = true;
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
                                                phi_35748_ = true;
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
                                    phi_33577_ = _e2327_;
                                    phi_5408_ = type_15_(0u, 4u);
                                    loop {
                                        let _e2381_ = phi_33577_;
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
                                                    phi_23606_ = true;
                                                } else {
                                                    phi_23606_ = (0f >= _e2727_);
                                                }
                                                let _e2731_ = phi_23606_;
                                                let _e2732_ = select(_e2727_, 0f, _e2731_);
                                                if (_e2725_ != _e2725_) {
                                                    phi_23666_ = true;
                                                } else {
                                                    phi_23666_ = (0.00001f >= _e2725_);
                                                }
                                                let _e2736_ = phi_23666_;
                                                let _e2737_ = select(_e2725_, 0.00001f, _e2736_);
                                                if (_e2732_ != _e2732_) {
                                                    phi_23726_ = true;
                                                } else {
                                                    phi_23726_ = (0f >= _e2732_);
                                                }
                                                let _e2741_ = phi_23726_;
                                                let _e2745_ = (1f + (_e2737_ * (_e2737_ + select(_e2732_, 0f, _e2741_))));
                                                let _e2748_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2745_)));
                                                let _e2752_ = (_e2748_ + (_e2748_ * (1f - (_e2745_ * _e2748_))));
                                                let _e2756_ = (_e2752_ + (_e2752_ * (1f - (_e2745_ * _e2752_))));
                                                let _e2757_ = (_e2737_ * _e2756_);
                                                let _e2758_ = (_e2737_ * _e2757_);
                                                if (_e2719_ < 256u) {
                                                } else {
                                                    phi_33758_ = true;
                                                    break;
                                                }
                                                let _e2761_ = aux_scratch[_e2719_];
                                                if (_e2723_ < 256u) {
                                                } else {
                                                    phi_33758_ = true;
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
                                                    phi_33758_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e2796_] = _e2795_;
                                                let _e2799_ = (_e2766_ + 128u);
                                                let _e2800_ = (_e2799_ + _e197_);
                                                let _e2801_ = (_e2800_ < 1536u);
                                                if _e2801_ {
                                                } else {
                                                    phi_33758_ = true;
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
                                                                phi_33708_ = true;
                                                                break;
                                                            }
                                                            let _e2824_ = scan_scratch[_e2821_];
                                                            let _e2825_ = (_e2799_ + _e2820_);
                                                            if (_e2825_ < 1536u) {
                                                            } else {
                                                                phi_33708_ = true;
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
                                                            phi_33708_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e2796_] = _e2840_;
                                                        if _e2801_ {
                                                        } else {
                                                            phi_33708_ = true;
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
                                                    phi_33708_ = _e2381_;
                                                    if !(_e2817_) {
                                                        break;
                                                    }
                                                }
                                                let _e2868_ = phi_33708_;
                                                phi_33758_ = _e2868_;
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
                                                        phi_33758_ = true;
                                                        break;
                                                    }
                                                    let _e2874_ = scan_scratch[_e2871_];
                                                    let _e2875_ = (_e2799_ + _e2870_);
                                                    if (_e2875_ < 1536u) {
                                                    } else {
                                                        phi_33758_ = true;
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
                                                        phi_33758_ = true;
                                                        break;
                                                    }
                                                    let _e2890_ = scan_scratch[_e2887_];
                                                    let _e2891_ = (_e2799_ + _e2886_);
                                                    if (_e2891_ < 1536u) {
                                                    } else {
                                                        phi_33758_ = true;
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
                                                    phi_33758_ = true;
                                                    break;
                                                }
                                                let _e2938_ = aux_scratch[_e2495_];
                                                if (_e2499_ < 256u) {
                                                } else {
                                                    phi_33758_ = true;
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
                                                    phi_33758_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e2946_] = _e2935_.member;
                                                let _e2950_ = (_e2943_ + 128u);
                                                let _e2951_ = (_e2950_ + _e2944_);
                                                let _e2952_ = (_e2951_ < 1536u);
                                                if _e2952_ {
                                                } else {
                                                    phi_33758_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e2951_] = _e2935_.member_1_;
                                                let _e2955_ = (_e2943_ + 256u);
                                                let _e2956_ = (_e2955_ + _e2944_);
                                                let _e2957_ = (_e2956_ < 1536u);
                                                if _e2957_ {
                                                } else {
                                                    phi_33758_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e2956_] = _e2935_.member_2_;
                                                let _e2960_ = (_e2943_ + 384u);
                                                let _e2961_ = (_e2960_ + _e2944_);
                                                let _e2962_ = (_e2961_ < 1536u);
                                                if _e2962_ {
                                                } else {
                                                    phi_33758_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e2961_] = _e2935_.member_3_;
                                                let _e2965_ = (_e2943_ + 512u);
                                                let _e2966_ = (_e2965_ + _e2944_);
                                                let _e2967_ = (_e2966_ < 1536u);
                                                if _e2967_ {
                                                } else {
                                                    phi_33758_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e2966_] = _e2935_.member_4_;
                                                let _e2970_ = (_e2943_ + 640u);
                                                let _e2971_ = (_e2970_ + _e2944_);
                                                let _e2972_ = (_e2971_ < 1536u);
                                                if _e2972_ {
                                                } else {
                                                    phi_33758_ = true;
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
                                                                phi_33745_ = true;
                                                                break;
                                                            }
                                                            let _e2985_ = scan_scratch[_e2982_];
                                                            let _e2986_ = (_e2950_ + _e2981_);
                                                            if (_e2986_ < 1536u) {
                                                            } else {
                                                                phi_33745_ = true;
                                                                break;
                                                            }
                                                            let _e2989_ = scan_scratch[_e2986_];
                                                            let _e2990_ = (_e2955_ + _e2981_);
                                                            if (_e2990_ < 1536u) {
                                                            } else {
                                                                phi_33745_ = true;
                                                                break;
                                                            }
                                                            let _e2993_ = scan_scratch[_e2990_];
                                                            let _e2994_ = (_e2960_ + _e2981_);
                                                            if (_e2994_ < 1536u) {
                                                            } else {
                                                                phi_33745_ = true;
                                                                break;
                                                            }
                                                            let _e2997_ = scan_scratch[_e2994_];
                                                            let _e2998_ = (_e2965_ + _e2981_);
                                                            if (_e2998_ < 1536u) {
                                                            } else {
                                                                phi_33745_ = true;
                                                                break;
                                                            }
                                                            let _e3001_ = scan_scratch[_e2998_];
                                                            let _e3002_ = (_e2970_ + _e2981_);
                                                            if (_e3002_ < 1536u) {
                                                            } else {
                                                                phi_33745_ = true;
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
                                                            phi_33745_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e2946_] = _e3034_.member;
                                                        if _e2952_ {
                                                        } else {
                                                            phi_33745_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e2951_] = _e3034_.member_1_;
                                                        if _e2957_ {
                                                        } else {
                                                            phi_33745_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e2956_] = _e3034_.member_2_;
                                                        if _e2962_ {
                                                        } else {
                                                            phi_33745_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e2961_] = _e3034_.member_3_;
                                                        if _e2967_ {
                                                        } else {
                                                            phi_33745_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e2966_] = _e3034_.member_4_;
                                                        if _e2972_ {
                                                        } else {
                                                            phi_33745_ = true;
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
                                                    phi_33745_ = _e2868_;
                                                    if !(_e2978_) {
                                                        break;
                                                    }
                                                }
                                                let _e3049_ = phi_33745_;
                                                phi_33758_ = _e3049_;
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
                                                        phi_33758_ = true;
                                                        break;
                                                    }
                                                    let _e3055_ = scan_scratch[_e3052_];
                                                    let _e3056_ = (_e2950_ + _e3051_);
                                                    if (_e3056_ < 1536u) {
                                                    } else {
                                                        phi_33758_ = true;
                                                        break;
                                                    }
                                                    let _e3059_ = scan_scratch[_e3056_];
                                                    let _e3060_ = (_e2955_ + _e3051_);
                                                    if (_e3060_ < 1536u) {
                                                    } else {
                                                        phi_33758_ = true;
                                                        break;
                                                    }
                                                    let _e3063_ = scan_scratch[_e3060_];
                                                    let _e3064_ = (_e2960_ + _e3051_);
                                                    if (_e3064_ < 1536u) {
                                                    } else {
                                                        phi_33758_ = true;
                                                        break;
                                                    }
                                                    let _e3067_ = scan_scratch[_e3064_];
                                                    let _e3068_ = (_e2965_ + _e3051_);
                                                    if (_e3068_ < 1536u) {
                                                    } else {
                                                        phi_33758_ = true;
                                                        break;
                                                    }
                                                    let _e3071_ = scan_scratch[_e3068_];
                                                    let _e3072_ = (_e2970_ + _e3051_);
                                                    if (_e3072_ < 1536u) {
                                                    } else {
                                                        phi_33758_ = true;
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
                                                        phi_33758_ = true;
                                                        break;
                                                    }
                                                    let _e3097_ = scan_scratch[_e3094_];
                                                    let _e3098_ = (_e2950_ + _e3093_);
                                                    if (_e3098_ < 1536u) {
                                                    } else {
                                                        phi_33758_ = true;
                                                        break;
                                                    }
                                                    let _e3101_ = scan_scratch[_e3098_];
                                                    let _e3102_ = (_e2955_ + _e3093_);
                                                    if (_e3102_ < 1536u) {
                                                    } else {
                                                        phi_33758_ = true;
                                                        break;
                                                    }
                                                    let _e3105_ = scan_scratch[_e3102_];
                                                    let _e3106_ = (_e2960_ + _e3093_);
                                                    if (_e3106_ < 1536u) {
                                                    } else {
                                                        phi_33758_ = true;
                                                        break;
                                                    }
                                                    let _e3109_ = scan_scratch[_e3106_];
                                                    let _e3110_ = (_e2965_ + _e3093_);
                                                    if (_e3110_ < 1536u) {
                                                    } else {
                                                        phi_33758_ = true;
                                                        break;
                                                    }
                                                    let _e3113_ = scan_scratch[_e3110_];
                                                    let _e3114_ = (_e2970_ + _e3093_);
                                                    if (_e3114_ < 1536u) {
                                                    } else {
                                                        phi_33758_ = true;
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
                                                        phi_33758_ = true;
                                                        break;
                                                    }
                                                    lane_buf[_e3148_] = (((((_e3086_[1] + (_e2923_ * _e3086_[0])) + (_e2924_ * _e3130_)) * _e2445_) + (_e3132_ * (_e2452_ + (_e2459_ * _e2908_)))) + (_e2492_ * _e2466_));
                                                    let _e3154_ = (((_e3145_ + (_e3144_ + 1u)) * 128u) + _e2944_);
                                                    if (_e3154_ < 2048u) {
                                                    } else {
                                                        phi_33758_ = true;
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
                                                        phi_33758_ = true;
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
                                                        phi_33758_ = true;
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
                                                        phi_33758_ = true;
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
                                                        phi_33758_ = true;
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
                                                        phi_33758_ = true;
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
                                                        phi_33758_ = true;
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
                                                        phi_33758_ = true;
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
                                                        phi_33758_ = true;
                                                        break;
                                                    }
                                                    aux_scratch[_e3250_] = bitcast<f32>(select(_e3242_, 0u, _e3247_));
                                                }
                                                workgroupBarrier();
                                                phi_33760_ = _e3049_;
                                            } else {
                                                if (_e2495_ < 256u) {
                                                } else {
                                                    phi_33758_ = true;
                                                    break;
                                                }
                                                let _e2504_ = aux_scratch[_e2495_];
                                                if (_e2499_ < 256u) {
                                                } else {
                                                    phi_33758_ = true;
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
                                                    phi_33758_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e2539_] = _e2538_;
                                                let _e2542_ = (_e2509_ + 128u);
                                                let _e2543_ = (_e2542_ + _e197_);
                                                let _e2544_ = (_e2543_ < 1536u);
                                                if _e2544_ {
                                                } else {
                                                    phi_33758_ = true;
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
                                                                phi_33556_ = true;
                                                                break;
                                                            }
                                                            let _e2567_ = scan_scratch[_e2564_];
                                                            let _e2568_ = (_e2542_ + _e2563_);
                                                            if (_e2568_ < 1536u) {
                                                            } else {
                                                                phi_33556_ = true;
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
                                                            phi_33556_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e2539_] = _e2583_;
                                                        if _e2544_ {
                                                        } else {
                                                            phi_33556_ = true;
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
                                                    phi_33556_ = _e2381_;
                                                    if !(_e2560_) {
                                                        break;
                                                    }
                                                }
                                                let _e2611_ = phi_33556_;
                                                phi_33758_ = _e2611_;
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
                                                        phi_33758_ = true;
                                                        break;
                                                    }
                                                    let _e2617_ = scan_scratch[_e2614_];
                                                    let _e2618_ = (_e2542_ + _e2613_);
                                                    if (_e2618_ < 1536u) {
                                                    } else {
                                                        phi_33758_ = true;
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
                                                        phi_33758_ = true;
                                                        break;
                                                    }
                                                    let _e2633_ = scan_scratch[_e2630_];
                                                    let _e2634_ = (_e2542_ + _e2629_);
                                                    if (_e2634_ < 1536u) {
                                                    } else {
                                                        phi_33758_ = true;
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
                                                        phi_33758_ = true;
                                                        break;
                                                    }
                                                    lane_buf[_e2659_] = (((((_e2623_ + (_e2431_ * _e2625_)) + (_e2438_ * _e2641_)) * _e2445_) + (_e2644_ * (_e2452_ + (_e2459_ * _e2410_)))) + (_e2492_ * _e2466_));
                                                    let _e2665_ = (((_e2655_ + (_e2654_ + 1u)) * 128u) + _e2658_);
                                                    if (_e2665_ < 2048u) {
                                                    } else {
                                                        phi_33758_ = true;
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
                                                        phi_33758_ = true;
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
                                                        phi_33758_ = true;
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
                                                        phi_33758_ = true;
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
                                                        phi_33758_ = true;
                                                        break;
                                                    }
                                                    aux_scratch[_e2713_] = bitcast<f32>(select(_e2705_, 0u, _e2710_));
                                                }
                                                workgroupBarrier();
                                                phi_33760_ = _e2611_;
                                            }
                                            let _e3254_ = phi_33760_;
                                            phi_33759_ = _e3254_;
                                        } else {
                                            phi_33759_ = _e2381_;
                                        }
                                        let _e3256_ = phi_33759_;
                                        phi_33577_ = _e3256_;
                                        phi_5408_ = _e2396_;
                                        phi_33758_ = _e3256_;
                                        if !(_e2402_) {
                                            break;
                                        }
                                    }
                                    let _e3259_ = phi_33758_;
                                    phi_35748_ = _e3259_;
                                    if _e3259_ {
                                        break;
                                    }
                                    phi_33825_ = _e3259_;
                                    phi_8095_ = type_15_(0u, 4u);
                                    loop {
                                        let _e3261_ = phi_33825_;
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
                                                        phi_33903_ = true;
                                                        break;
                                                    }
                                                    let _e3442_ = lane_buf[_e3439_];
                                                    let _e3445_ = (((_e3435_ + _e3434_) * 128u) + _e3438_);
                                                    if (_e3445_ < 2048u) {
                                                    } else {
                                                        phi_33903_ = true;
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
                                                        phi_23786_ = true;
                                                    } else {
                                                        phi_23786_ = (1000000000000000000f <= _e3467_);
                                                    }
                                                    let _e3471_ = phi_23786_;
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
                                                        phi_23801_ = true;
                                                    } else {
                                                        phi_23801_ = (0f >= _e3545_);
                                                    }
                                                    let _e3549_ = phi_23801_;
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
                                                    phi_33903_ = true;
                                                    break;
                                                }
                                                let _e3618_ = aux_scratch[_e3615_];
                                                let _e3621_ = select(0u, 256u, _e200_);
                                                let _e3622_ = (_e197_ & 127u);
                                                let _e3623_ = (_e3621_ + _e3622_);
                                                let _e3624_ = (_e3623_ < 1536u);
                                                if _e3624_ {
                                                } else {
                                                    phi_33903_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e3623_] = _e3612_.member;
                                                let _e3626_ = (_e3621_ + 128u);
                                                let _e3627_ = (_e3626_ + _e3622_);
                                                let _e3628_ = (_e3627_ < 1536u);
                                                if _e3628_ {
                                                } else {
                                                    phi_33903_ = true;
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
                                                                phi_33799_ = true;
                                                                break;
                                                            }
                                                            let _e3641_ = scan_scratch[_e3638_];
                                                            let _e3642_ = (_e3626_ + _e3637_);
                                                            if (_e3642_ < 1536u) {
                                                            } else {
                                                                phi_33799_ = true;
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
                                                            phi_33799_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e3623_] = _e3653_.member;
                                                        if _e3628_ {
                                                        } else {
                                                            phi_33799_ = true;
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
                                                    phi_33799_ = _e3261_;
                                                    if !(_e3634_) {
                                                        break;
                                                    }
                                                }
                                                let _e3664_ = phi_33799_;
                                                phi_33903_ = _e3664_;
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
                                                        phi_33903_ = true;
                                                        break;
                                                    }
                                                    let _e3681_ = scan_scratch[_e3678_];
                                                    let _e3682_ = (_e3626_ + _e3677_);
                                                    if (_e3682_ < 1536u) {
                                                    } else {
                                                        phi_33903_ = true;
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
                                                        phi_33903_ = true;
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
                                                        phi_33903_ = true;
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
                                                        phi_33903_ = true;
                                                        break;
                                                    }
                                                    aux_scratch[_e3724_] = bitcast<f32>(select(_e3716_, 0u, _e3721_));
                                                }
                                                workgroupBarrier();
                                                phi_33905_ = _e3664_;
                                            } else {
                                                phi_33905_ = _e3261_;
                                            }
                                            let _e3728_ = phi_33905_;
                                            phi_33904_ = _e3728_;
                                        } else {
                                            phi_33904_ = _e3261_;
                                        }
                                        let _e3730_ = phi_33904_;
                                        phi_33825_ = _e3730_;
                                        phi_8095_ = _e3276_;
                                        phi_33903_ = _e3730_;
                                        if !(_e3282_) {
                                            break;
                                        }
                                    }
                                    let _e3733_ = phi_33903_;
                                    phi_35748_ = _e3733_;
                                    if _e3733_ {
                                        break;
                                    }
                                    if _e236_ {
                                        phi_34050_ = _e3733_;
                                        phi_9824_ = type_15_(0u, 4u);
                                        loop {
                                            let _e4069_ = phi_34050_;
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
                                                    phi_34493_ = _e4069_;
                                                } else {
                                                    if _e2358_ {
                                                        let _e4246_ = ((((_e4086_.member_1_ * 4u) + select(0u, 2u, _e200_)) * 128u) + (_e197_ & 127u));
                                                        if (_e4246_ < 2048u) {
                                                        } else {
                                                            phi_34491_ = true;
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
                                                            phi_34491_ = true;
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
                                                        phi_34491_ = true;
                                                        break;
                                                    }
                                                    let _e4268_ = aux_scratch[_e4265_];
                                                    let _e4271_ = (select(512u, 640u, _e200_) + _e197_);
                                                    let _e4272_ = (_e4271_ < 1536u);
                                                    if _e4272_ {
                                                    } else {
                                                        phi_34491_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e4271_] = _e4268_;
                                                    workgroupBarrier();
                                                    phi_34022_ = _e4069_;
                                                    phi_10969_ = type_15_(0u, 6u);
                                                    phi_10972_ = _e4268_;
                                                    phi_10974_ = false;
                                                    loop {
                                                        let _e4275_ = phi_34022_;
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
                                                                phi_34310_ = _e4275_;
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
                                                                        phi_34308_ = true;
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
                                                                        phi_24296_ = true;
                                                                    } else {
                                                                        phi_24296_ = (1000000000000000000f <= _e4319_);
                                                                    }
                                                                    let _e4323_ = phi_24296_;
                                                                    let _e4326_ = (_e4209_ <= 0f);
                                                                    let _e4327_ = select((_e4209_ * select(_e4319_, 1000000000000000000f, _e4323_)), 0f, _e4326_);
                                                                    let _e4328_ = (1f + _e4327_);
                                                                    let _e4331_ = bitcast<f32>((2129859011u - bitcast<u32>(_e4328_)));
                                                                    let _e4335_ = (_e4331_ + (_e4331_ * (1f - (_e4328_ * _e4331_))));
                                                                    let _e4343_ = (1f - (_e4171_ * select((_e4335_ + (_e4335_ * (1f - (_e4328_ * _e4335_)))), 1f, (_e4327_ <= 0f))));
                                                                    if (_e4343_ != _e4343_) {
                                                                        phi_24356_ = true;
                                                                    } else {
                                                                        phi_24356_ = (0f >= _e4343_);
                                                                    }
                                                                    let _e4347_ = phi_24356_;
                                                                    let _e4348_ = select(_e4343_, 0f, _e4347_);
                                                                    if (_e4348_ != _e4348_) {
                                                                        phi_24416_ = true;
                                                                    } else {
                                                                        phi_24416_ = (1f <= _e4348_);
                                                                    }
                                                                    let _e4352_ = phi_24416_;
                                                                    let _e4353_ = select(_e4348_, 1f, _e4352_);
                                                                    let _e4354_ = (_e4152_ * _e4306_);
                                                                    let _e4355_ = (1f - _e4228_);
                                                                    let _e4356_ = (_e4190_ * _e4355_);
                                                                    let _e4358_ = (_e4307_ - (_e4356_ * _e4354_));
                                                                    if (_e4358_ != _e4358_) {
                                                                        phi_24476_ = true;
                                                                    } else {
                                                                        phi_24476_ = (-1f >= _e4358_);
                                                                    }
                                                                    let _e4362_ = phi_24476_;
                                                                    let _e4363_ = select(_e4358_, -1f, _e4362_);
                                                                    if (_e4363_ != _e4363_) {
                                                                        phi_24536_ = true;
                                                                    } else {
                                                                        phi_24536_ = (1f <= _e4363_);
                                                                    }
                                                                    let _e4367_ = phi_24536_;
                                                                    let _e4368_ = select(_e4363_, 1f, _e4367_);
                                                                    let _e4377_ = select(0f, _e4358_, (bitcast<f32>((bitcast<u32>(_e4358_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                                    let _e4378_ = (_e4377_ * 499.99997f);
                                                                    if (_e4378_ != _e4378_) {
                                                                        phi_24596_ = true;
                                                                    } else {
                                                                        phi_24596_ = (0f >= _e4378_);
                                                                    }
                                                                    let _e4382_ = phi_24596_;
                                                                    let _e4383_ = select(_e4378_, 0f, _e4382_);
                                                                    if (_e4383_ != _e4383_) {
                                                                        phi_24656_ = true;
                                                                    } else {
                                                                        phi_24656_ = (1f <= _e4383_);
                                                                    }
                                                                    let _e4387_ = phi_24656_;
                                                                    let _e4388_ = select(_e4383_, 1f, _e4387_);
                                                                    let _e4394_ = (_e4377_ - 0.002f);
                                                                    if (_e4394_ != _e4394_) {
                                                                        phi_24716_ = true;
                                                                    } else {
                                                                        phi_24716_ = (0f >= _e4394_);
                                                                    }
                                                                    let _e4398_ = phi_24716_;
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
                                                                        phi_24776_ = true;
                                                                    } else {
                                                                        phi_24776_ = (1000000000000000000f <= _e4452_);
                                                                    }
                                                                    let _e4456_ = phi_24776_;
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
                                                                                            phi_24866_ = true;
                                                                                        } else {
                                                                                            phi_24866_ = (0.000001f >= _e4624_);
                                                                                        }
                                                                                        let _e4628_ = phi_24866_;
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
                                                                                            phi_24806_ = true;
                                                                                        } else {
                                                                                            phi_24806_ = (0.000001f >= _e4586_);
                                                                                        }
                                                                                        let _e4597_ = phi_24806_;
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
                                                                        phi_34308_ = true;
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
                                                                        phi_34308_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4682_ = aux_scratch[_e4679_];
                                                                    if _e4680_ {
                                                                    } else {
                                                                        phi_34308_ = true;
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
                                                                                    phi_34013_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e4692_ = aux_scratch[_e4689_];
                                                                                let _e4693_ = (_e4689_ + _e4686_);
                                                                                if (_e4693_ < 256u) {
                                                                                } else {
                                                                                    phi_34013_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e4696_ = aux_scratch[_e4693_];
                                                                                if _e4690_ {
                                                                                } else {
                                                                                    phi_34013_ = true;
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
                                                                    phi_34013_ = _e4275_;
                                                                    if !(_e4687_) {
                                                                        break;
                                                                    }
                                                                }
                                                                let _e4705_ = phi_34013_;
                                                                phi_34308_ = _e4705_;
                                                                if _e4705_ {
                                                                    break;
                                                                }
                                                                let _e4707_ = aux_scratch[48];
                                                                workgroupBarrier();
                                                                if (_e4707_ <= 0.0000005f) {
                                                                    phi_34311_ = _e4705_;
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
                                                                        phi_34308_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e4718_] = _e4713_.member;
                                                                    let _e4721_ = (_e4716_ + 128u);
                                                                    let _e4722_ = (_e4721_ + _e4717_);
                                                                    let _e4723_ = (_e4722_ < 1536u);
                                                                    if _e4723_ {
                                                                    } else {
                                                                        phi_34308_ = true;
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
                                                                                    phi_34197_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e4736_ = scan_scratch[_e4733_];
                                                                                let _e4737_ = (_e4721_ + _e4732_);
                                                                                if (_e4737_ < 1536u) {
                                                                                } else {
                                                                                    phi_34197_ = true;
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
                                                                                phi_34197_ = true;
                                                                                break;
                                                                            }
                                                                            scan_scratch[_e4718_] = _e4748_.member;
                                                                            if _e4723_ {
                                                                            } else {
                                                                                phi_34197_ = true;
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
                                                                        phi_34197_ = _e4705_;
                                                                        if !(_e4729_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e4759_ = phi_34197_;
                                                                    phi_34308_ = _e4759_;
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
                                                                            phi_34308_ = true;
                                                                            break;
                                                                        }
                                                                        if ((_e4721_ + _e4772_) < 1536u) {
                                                                        } else {
                                                                            phi_34308_ = true;
                                                                            break;
                                                                        }
                                                                    }
                                                                    workgroupBarrier();
                                                                    phi_34212_ = _e4759_;
                                                                    phi_12398_ = type_36_(0i, 3i);
                                                                    phi_12401_ = _e4279_;
                                                                    phi_12403_ = 1f;
                                                                    phi_12405_ = false;
                                                                    phi_12407_ = _e4281_;
                                                                    loop {
                                                                        let _e4779_ = phi_34212_;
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
                                                                                phi_34302_ = true;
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
                                                                                phi_34304_ = _e4779_;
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
                                                                                    phi_34302_ = true;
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
                                                                                        phi_34302_ = true;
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
                                                                                        phi_24926_ = true;
                                                                                    } else {
                                                                                        phi_24926_ = (1000000000000000000f <= _e4877_);
                                                                                    }
                                                                                    let _e4881_ = phi_24926_;
                                                                                    let _e4885_ = select((_e4209_ * select(_e4877_, 1000000000000000000f, _e4881_)), 0f, (_e4209_ <= 0f));
                                                                                    let _e4886_ = (1f + _e4885_);
                                                                                    let _e4889_ = bitcast<f32>((2129859011u - bitcast<u32>(_e4886_)));
                                                                                    let _e4893_ = (_e4889_ + (_e4889_ * (1f - (_e4886_ * _e4889_))));
                                                                                    let _e4901_ = (1f - (_e4171_ * select((_e4893_ + (_e4893_ * (1f - (_e4886_ * _e4893_)))), 1f, (_e4885_ <= 0f))));
                                                                                    if (_e4901_ != _e4901_) {
                                                                                        phi_24986_ = true;
                                                                                    } else {
                                                                                        phi_24986_ = (0f >= _e4901_);
                                                                                    }
                                                                                    let _e4905_ = phi_24986_;
                                                                                    let _e4906_ = select(_e4901_, 0f, _e4905_);
                                                                                    if (_e4906_ != _e4906_) {
                                                                                        phi_25046_ = true;
                                                                                    } else {
                                                                                        phi_25046_ = (1f <= _e4906_);
                                                                                    }
                                                                                    let _e4910_ = phi_25046_;
                                                                                    let _e4911_ = select(_e4906_, 1f, _e4910_);
                                                                                    let _e4912_ = (_e4152_ * _e4864_);
                                                                                    let _e4913_ = (1f - _e4228_);
                                                                                    let _e4916_ = ((_e4236_ * _e4251_) - ((_e4190_ * _e4913_) * _e4912_));
                                                                                    if (_e4916_ != _e4916_) {
                                                                                        phi_25106_ = true;
                                                                                    } else {
                                                                                        phi_25106_ = (-1f >= _e4916_);
                                                                                    }
                                                                                    let _e4920_ = phi_25106_;
                                                                                    let _e4921_ = select(_e4916_, -1f, _e4920_);
                                                                                    if (_e4921_ != _e4921_) {
                                                                                        phi_25166_ = true;
                                                                                    } else {
                                                                                        phi_25166_ = (1f <= _e4921_);
                                                                                    }
                                                                                    let _e4925_ = phi_25166_;
                                                                                    let _e4926_ = select(_e4921_, 1f, _e4925_);
                                                                                    let _e4935_ = select(0f, _e4916_, (bitcast<f32>((bitcast<u32>(_e4916_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                                                    let _e4936_ = (_e4935_ * 499.99997f);
                                                                                    if (_e4936_ != _e4936_) {
                                                                                        phi_25226_ = true;
                                                                                    } else {
                                                                                        phi_25226_ = (0f >= _e4936_);
                                                                                    }
                                                                                    let _e4940_ = phi_25226_;
                                                                                    let _e4941_ = select(_e4936_, 0f, _e4940_);
                                                                                    if (_e4941_ != _e4941_) {
                                                                                        phi_25286_ = true;
                                                                                    } else {
                                                                                        phi_25286_ = (1f <= _e4941_);
                                                                                    }
                                                                                    let _e4945_ = phi_25286_;
                                                                                    let _e4946_ = select(_e4941_, 1f, _e4945_);
                                                                                    let _e4952_ = (_e4935_ - 0.002f);
                                                                                    if (_e4952_ != _e4952_) {
                                                                                        phi_25346_ = true;
                                                                                    } else {
                                                                                        phi_25346_ = (0f >= _e4952_);
                                                                                    }
                                                                                    let _e4956_ = phi_25346_;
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
                                                                                                            phi_25496_ = true;
                                                                                                        } else {
                                                                                                            phi_25496_ = (0.000001f >= _e5026_);
                                                                                                        }
                                                                                                        let _e5030_ = phi_25496_;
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
                                                                                                            phi_25436_ = true;
                                                                                                        } else {
                                                                                                            phi_25436_ = (0.000001f >= _e4988_);
                                                                                                        }
                                                                                                        let _e4999_ = phi_25436_;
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
                                                                                        phi_34302_ = true;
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
                                                                                        phi_34302_ = true;
                                                                                        break;
                                                                                    }
                                                                                    let _e5082_ = aux_scratch[_e5079_];
                                                                                    if _e5080_ {
                                                                                    } else {
                                                                                        phi_34302_ = true;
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
                                                                                                    phi_34203_ = true;
                                                                                                    break;
                                                                                                }
                                                                                                let _e5092_ = aux_scratch[_e5089_];
                                                                                                let _e5093_ = (_e5089_ + _e5086_);
                                                                                                if (_e5093_ < 256u) {
                                                                                                } else {
                                                                                                    phi_34203_ = true;
                                                                                                    break;
                                                                                                }
                                                                                                let _e5096_ = aux_scratch[_e5093_];
                                                                                                if _e5090_ {
                                                                                                } else {
                                                                                                    phi_34203_ = true;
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
                                                                                    phi_34203_ = _e4779_;
                                                                                    if !(_e5087_) {
                                                                                        break;
                                                                                    }
                                                                                }
                                                                                let _e5105_ = phi_34203_;
                                                                                phi_34302_ = _e5105_;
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
                                                                                        phi_34302_ = true;
                                                                                        break;
                                                                                    }
                                                                                    scan_scratch[_e4271_] = _e4855_;
                                                                                    workgroupBarrier();
                                                                                    phi_13830_ = select(_e4789_, true, (_e5106_ <= 0.0000005f));
                                                                                } else {
                                                                                    phi_13830_ = _e4789_;
                                                                                }
                                                                                let _e5114_ = phi_13830_;
                                                                                phi_34304_ = _e5105_;
                                                                                phi_13832_ = select(_e4783_, _e4855_, _e5110_);
                                                                                phi_13833_ = (_e4785_ * 0.5f);
                                                                                phi_13834_ = select(_e4787_, true, _e5110_);
                                                                                phi_13835_ = _e5114_;
                                                                            }
                                                                            let _e5119_ = phi_34304_;
                                                                            let _e5121_ = phi_13832_;
                                                                            let _e5123_ = phi_13833_;
                                                                            let _e5125_ = phi_13834_;
                                                                            let _e5127_ = phi_13835_;
                                                                            phi_34303_ = _e5119_;
                                                                            phi_12402_ = _e5121_;
                                                                            phi_12404_ = _e5123_;
                                                                            phi_12406_ = _e5125_;
                                                                            phi_12408_ = _e5127_;
                                                                        } else {
                                                                            phi_34303_ = _e4779_;
                                                                            phi_12402_ = f32();
                                                                            phi_12404_ = f32();
                                                                            phi_12406_ = bool();
                                                                            phi_12408_ = bool();
                                                                        }
                                                                        let _e5129_ = phi_34303_;
                                                                        let _e5131_ = phi_12402_;
                                                                        let _e5133_ = phi_12404_;
                                                                        let _e5135_ = phi_12406_;
                                                                        let _e5137_ = phi_12408_;
                                                                        phi_34212_ = _e5129_;
                                                                        phi_12398_ = _e4816_;
                                                                        phi_12401_ = _e5131_;
                                                                        phi_12403_ = _e5133_;
                                                                        phi_12405_ = _e5135_;
                                                                        phi_12407_ = _e5137_;
                                                                        phi_34302_ = _e5129_;
                                                                        if !(_e4822_) {
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e5140_ = phi_34302_;
                                                                    phi_34308_ = _e5140_;
                                                                    if _e5140_ {
                                                                        break;
                                                                    }
                                                                    phi_34311_ = _e5140_;
                                                                    let _e11970_ = local_36_;
                                                                    phi_13836_ = _e11970_;
                                                                    let _e11973_ = local_37_;
                                                                    phi_13837_ = _e11973_;
                                                                }
                                                                let _e5142_ = phi_34311_;
                                                                let _e5144_ = phi_13836_;
                                                                let _e5146_ = phi_13837_;
                                                                phi_34310_ = _e5142_;
                                                                phi_13838_ = _e5144_;
                                                                phi_13839_ = _e5146_;
                                                            }
                                                            let _e5148_ = phi_34310_;
                                                            let _e5150_ = phi_13838_;
                                                            let _e5152_ = phi_13839_;
                                                            phi_34309_ = _e5148_;
                                                            phi_10973_ = _e5150_;
                                                            phi_10975_ = _e5152_;
                                                        } else {
                                                            phi_34309_ = _e4275_;
                                                            phi_10973_ = f32();
                                                            phi_10975_ = bool();
                                                        }
                                                        let _e5154_ = phi_34309_;
                                                        let _e5156_ = phi_10973_;
                                                        let _e5158_ = phi_10975_;
                                                        phi_34022_ = _e5154_;
                                                        phi_10969_ = _e4294_;
                                                        phi_10972_ = _e5156_;
                                                        phi_10974_ = _e5158_;
                                                        phi_34308_ = _e5154_;
                                                        if !(_e4299_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e5161_ = phi_34308_;
                                                    phi_34491_ = _e5161_;
                                                    if _e5161_ {
                                                        break;
                                                    }
                                                    if (_e197_ == 0u) {
                                                        phi_13853_ = _e4268_;
                                                    } else {
                                                        let _e5163_ = (_e4271_ - 1u);
                                                        if (_e5163_ < 1536u) {
                                                        } else {
                                                            phi_34491_ = true;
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
                                                            phi_25556_ = true;
                                                        } else {
                                                            phi_25556_ = (1000000000000000000f <= _e5184_);
                                                        }
                                                        let _e5188_ = phi_25556_;
                                                        let _e5191_ = (_e4209_ <= 0f);
                                                        let _e5192_ = select((_e4209_ * select(_e5184_, 1000000000000000000f, _e5188_)), 0f, _e5191_);
                                                        let _e5193_ = (1f + _e5192_);
                                                        let _e5196_ = bitcast<f32>((2129859011u - bitcast<u32>(_e5193_)));
                                                        let _e5200_ = (_e5196_ + (_e5196_ * (1f - (_e5193_ * _e5196_))));
                                                        let _e5208_ = (1f - (_e4171_ * select((_e5200_ + (_e5200_ * (1f - (_e5193_ * _e5200_)))), 1f, (_e5192_ <= 0f))));
                                                        if (_e5208_ != _e5208_) {
                                                            phi_25616_ = true;
                                                        } else {
                                                            phi_25616_ = (0f >= _e5208_);
                                                        }
                                                        let _e5212_ = phi_25616_;
                                                        let _e5213_ = select(_e5208_, 0f, _e5212_);
                                                        if (_e5213_ != _e5213_) {
                                                            phi_25676_ = true;
                                                        } else {
                                                            phi_25676_ = (1f <= _e5213_);
                                                        }
                                                        let _e5217_ = phi_25676_;
                                                        let _e5218_ = select(_e5213_, 1f, _e5217_);
                                                        let _e5219_ = (_e4152_ * _e5168_);
                                                        let _e5220_ = (1f - _e4228_);
                                                        let _e5221_ = (_e4190_ * _e5220_);
                                                        let _e5223_ = (_e5172_ - (_e5221_ * _e5219_));
                                                        if (_e5223_ != _e5223_) {
                                                            phi_25736_ = true;
                                                        } else {
                                                            phi_25736_ = (-1f >= _e5223_);
                                                        }
                                                        let _e5227_ = phi_25736_;
                                                        let _e5228_ = select(_e5223_, -1f, _e5227_);
                                                        if (_e5228_ != _e5228_) {
                                                            phi_25796_ = true;
                                                        } else {
                                                            phi_25796_ = (1f <= _e5228_);
                                                        }
                                                        let _e5232_ = phi_25796_;
                                                        let _e5233_ = select(_e5228_, 1f, _e5232_);
                                                        let _e5242_ = select(0f, _e5223_, (bitcast<f32>((bitcast<u32>(_e5223_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                        let _e5243_ = (_e5242_ * 499.99997f);
                                                        if (_e5243_ != _e5243_) {
                                                            phi_25856_ = true;
                                                        } else {
                                                            phi_25856_ = (0f >= _e5243_);
                                                        }
                                                        let _e5247_ = phi_25856_;
                                                        let _e5248_ = select(_e5243_, 0f, _e5247_);
                                                        if (_e5248_ != _e5248_) {
                                                            phi_25916_ = true;
                                                        } else {
                                                            phi_25916_ = (1f <= _e5248_);
                                                        }
                                                        let _e5252_ = phi_25916_;
                                                        let _e5253_ = select(_e5248_, 1f, _e5252_);
                                                        let _e5259_ = (_e5242_ - 0.002f);
                                                        if (_e5259_ != _e5259_) {
                                                            phi_25976_ = true;
                                                        } else {
                                                            phi_25976_ = (0f >= _e5259_);
                                                        }
                                                        let _e5263_ = phi_25976_;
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
                                                            phi_26036_ = true;
                                                        } else {
                                                            phi_26036_ = (1000000000000000000f <= _e5317_);
                                                        }
                                                        let _e5321_ = phi_26036_;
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
                                                                                phi_26126_ = true;
                                                                            } else {
                                                                                phi_26126_ = (0.000001f >= _e5494_);
                                                                            }
                                                                            let _e5498_ = phi_26126_;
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
                                                                                phi_26066_ = true;
                                                                            } else {
                                                                                phi_26066_ = (0.000001f >= _e5454_);
                                                                            }
                                                                            let _e5467_ = phi_26066_;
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
                                                            phi_34491_ = true;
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
                                                            phi_34491_ = true;
                                                            break;
                                                        }
                                                        let _e5552_ = aux_scratch[_e5549_];
                                                        if _e5550_ {
                                                        } else {
                                                            phi_34491_ = true;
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
                                                                        phi_34312_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5562_ = aux_scratch[_e5559_];
                                                                    let _e5563_ = (_e5559_ + _e5556_);
                                                                    if (_e5563_ < 256u) {
                                                                    } else {
                                                                        phi_34312_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5566_ = aux_scratch[_e5563_];
                                                                    if _e5560_ {
                                                                    } else {
                                                                        phi_34312_ = true;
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
                                                        phi_34312_ = _e5161_;
                                                        if !(_e5557_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e5575_ = phi_34312_;
                                                    phi_34491_ = _e5575_;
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
                                                                phi_34491_ = true;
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
                                                                        phi_34440_ = true;
                                                                        break;
                                                                    }
                                                                    let _e5674_ = lane_buf[_e5671_];
                                                                    let _e5677_ = (((_e5667_ + (_e5633_ + 1u)) * 128u) + _e5670_);
                                                                    let _e5678_ = (_e5677_ < 2048u);
                                                                    if _e5678_ {
                                                                    } else {
                                                                        phi_34440_ = true;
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
                                                                        phi_26186_ = true;
                                                                    } else {
                                                                        phi_26186_ = (1000000000000000000f <= _e5693_);
                                                                    }
                                                                    let _e5697_ = phi_26186_;
                                                                    let _e5701_ = select((_e4209_ * select(_e5693_, 1000000000000000000f, _e5697_)), 0f, (_e4209_ <= 0f));
                                                                    let _e5702_ = (1f + _e5701_);
                                                                    let _e5705_ = bitcast<f32>((2129859011u - bitcast<u32>(_e5702_)));
                                                                    let _e5709_ = (_e5705_ + (_e5705_ * (1f - (_e5702_ * _e5705_))));
                                                                    let _e5717_ = (1f - (_e4171_ * select((_e5709_ + (_e5709_ * (1f - (_e5702_ * _e5709_)))), 1f, (_e5701_ <= 0f))));
                                                                    if (_e5717_ != _e5717_) {
                                                                        phi_26246_ = true;
                                                                    } else {
                                                                        phi_26246_ = (0f >= _e5717_);
                                                                    }
                                                                    let _e5721_ = phi_26246_;
                                                                    let _e5722_ = select(_e5717_, 0f, _e5721_);
                                                                    if (_e5722_ != _e5722_) {
                                                                        phi_26306_ = true;
                                                                    } else {
                                                                        phi_26306_ = (1f <= _e5722_);
                                                                    }
                                                                    let _e5726_ = phi_26306_;
                                                                    let _e5727_ = select(_e5722_, 1f, _e5726_);
                                                                    let _e5728_ = (_e4152_ * _e5646_);
                                                                    let _e5729_ = (1f - _e4228_);
                                                                    let _e5732_ = ((_e4236_ * _e5674_) - ((_e4190_ * _e5729_) * _e5728_));
                                                                    if (_e5732_ != _e5732_) {
                                                                        phi_26366_ = true;
                                                                    } else {
                                                                        phi_26366_ = (-1f >= _e5732_);
                                                                    }
                                                                    let _e5736_ = phi_26366_;
                                                                    let _e5737_ = select(_e5732_, -1f, _e5736_);
                                                                    if (_e5737_ != _e5737_) {
                                                                        phi_26426_ = true;
                                                                    } else {
                                                                        phi_26426_ = (1f <= _e5737_);
                                                                    }
                                                                    let _e5741_ = phi_26426_;
                                                                    let _e5742_ = select(_e5737_, 1f, _e5741_);
                                                                    let _e5751_ = select(0f, _e5732_, (bitcast<f32>((bitcast<u32>(_e5732_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                                    let _e5752_ = (_e5751_ * 499.99997f);
                                                                    if (_e5752_ != _e5752_) {
                                                                        phi_26486_ = true;
                                                                    } else {
                                                                        phi_26486_ = (0f >= _e5752_);
                                                                    }
                                                                    let _e5756_ = phi_26486_;
                                                                    let _e5757_ = select(_e5752_, 0f, _e5756_);
                                                                    if (_e5757_ != _e5757_) {
                                                                        phi_26546_ = true;
                                                                    } else {
                                                                        phi_26546_ = (1f <= _e5757_);
                                                                    }
                                                                    let _e5761_ = phi_26546_;
                                                                    let _e5762_ = select(_e5757_, 1f, _e5761_);
                                                                    let _e5768_ = (_e5751_ - 0.002f);
                                                                    if (_e5768_ != _e5768_) {
                                                                        phi_26606_ = true;
                                                                    } else {
                                                                        phi_26606_ = (0f >= _e5768_);
                                                                    }
                                                                    let _e5772_ = phi_26606_;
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
                                                                        phi_34440_ = true;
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
                                                                phi_34440_ = _e5575_;
                                                                if !(_e5665_) {
                                                                    break;
                                                                }
                                                            }
                                                            let _e5797_ = phi_34440_;
                                                            phi_34491_ = _e5797_;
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
                                                                phi_34491_ = true;
                                                                break;
                                                            }
                                                            aux_scratch[_e5638_] = bitcast<f32>(select(_e5800_, 0u, _e5805_));
                                                            phi_34503_ = _e5797_;
                                                        } else {
                                                            phi_34503_ = _e5575_;
                                                        }
                                                        let _e5809_ = phi_34503_;
                                                        workgroupBarrier();
                                                        phi_34494_ = _e5809_;
                                                    } else {
                                                        workgroupBarrier();
                                                        if _e5544_ {
                                                            if _e2358_ {
                                                                let _e5579_ = (512u + _e197_);
                                                                if (_e5579_ < 1536u) {
                                                                } else {
                                                                    phi_34491_ = true;
                                                                    break;
                                                                }
                                                                let _e5582_ = scan_scratch[_e5579_];
                                                                let _e5583_ = (_e4086_.member_1_ * 4u);
                                                                let _e5586_ = (_e197_ & 127u);
                                                                let _e5587_ = (((_e5583_ + 1u) * 128u) + _e5586_);
                                                                if (_e5587_ < 2048u) {
                                                                } else {
                                                                    phi_34491_ = true;
                                                                    break;
                                                                }
                                                                lane_buf[_e5587_] = _e5582_;
                                                                let _e5590_ = (640u + _e197_);
                                                                if (_e5590_ < 1536u) {
                                                                } else {
                                                                    phi_34491_ = true;
                                                                    break;
                                                                }
                                                                let _e5593_ = scan_scratch[_e5590_];
                                                                let _e5596_ = (((_e5583_ + 3u) * 128u) + _e5586_);
                                                                if (_e5596_ < 2048u) {
                                                                } else {
                                                                    phi_34491_ = true;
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
                                                                    phi_34491_ = true;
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
                                                                    phi_34491_ = true;
                                                                    break;
                                                                }
                                                                aux_scratch[_e5613_] = bitcast<f32>(select(_e5605_, 0u, _e5610_));
                                                                let _e5616_ = (640u + _e5600_);
                                                                if (_e5616_ < 1536u) {
                                                                } else {
                                                                    phi_34491_ = true;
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
                                                                    phi_34491_ = true;
                                                                    break;
                                                                }
                                                                aux_scratch[_e5628_] = bitcast<f32>(select(_e5620_, 0u, _e5625_));
                                                            }
                                                        }
                                                        workgroupBarrier();
                                                        phi_34494_ = _e5575_;
                                                    }
                                                    let _e5811_ = phi_34494_;
                                                    phi_34493_ = _e5811_;
                                                }
                                                let _e5813_ = phi_34493_;
                                                phi_34492_ = _e5813_;
                                            } else {
                                                phi_34492_ = _e4069_;
                                            }
                                            let _e5815_ = phi_34492_;
                                            phi_34050_ = _e5815_;
                                            phi_9824_ = _e4084_;
                                            phi_34491_ = _e5815_;
                                            if !(_e4090_) {
                                                break;
                                            }
                                        }
                                        let _e5818_ = phi_34491_;
                                        phi_35748_ = _e5818_;
                                        if _e5818_ {
                                            break;
                                        }
                                        phi_34510_ = _e5818_;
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
                                                phi_34512_ = _e3733_;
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
                                                    phi_35748_ = true;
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
                                                            phi_33917_ = true;
                                                            break;
                                                        }
                                                        let _e3930_ = lane_buf[_e3927_];
                                                        let _e3933_ = (((_e3923_ + (_e3889_ + 1u)) * 128u) + _e3926_);
                                                        let _e3934_ = (_e3933_ < 2048u);
                                                        if _e3934_ {
                                                        } else {
                                                            phi_33917_ = true;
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
                                                            phi_23816_ = true;
                                                        } else {
                                                            phi_23816_ = (1000000000000000000f <= _e3949_);
                                                        }
                                                        let _e3953_ = phi_23816_;
                                                        let _e3957_ = select((_e3857_ * select(_e3949_, 1000000000000000000f, _e3953_)), 0f, (_e3857_ <= 0f));
                                                        let _e3958_ = (1f + _e3957_);
                                                        let _e3961_ = bitcast<f32>((2129859011u - bitcast<u32>(_e3958_)));
                                                        let _e3965_ = (_e3961_ + (_e3961_ * (1f - (_e3958_ * _e3961_))));
                                                        let _e3973_ = (1f - (_e3819_ * select((_e3965_ + (_e3965_ * (1f - (_e3958_ * _e3965_)))), 1f, (_e3957_ <= 0f))));
                                                        if (_e3973_ != _e3973_) {
                                                            phi_23876_ = true;
                                                        } else {
                                                            phi_23876_ = (0f >= _e3973_);
                                                        }
                                                        let _e3977_ = phi_23876_;
                                                        let _e3978_ = select(_e3973_, 0f, _e3977_);
                                                        if (_e3978_ != _e3978_) {
                                                            phi_23936_ = true;
                                                        } else {
                                                            phi_23936_ = (1f <= _e3978_);
                                                        }
                                                        let _e3982_ = phi_23936_;
                                                        let _e3983_ = select(_e3978_, 1f, _e3982_);
                                                        let _e3984_ = (_e3800_ * _e3902_);
                                                        let _e3985_ = (1f - _e3876_);
                                                        let _e3988_ = ((_e3884_ * _e3930_) - ((_e3838_ * _e3985_) * _e3984_));
                                                        if (_e3988_ != _e3988_) {
                                                            phi_23996_ = true;
                                                        } else {
                                                            phi_23996_ = (-1f >= _e3988_);
                                                        }
                                                        let _e3992_ = phi_23996_;
                                                        let _e3993_ = select(_e3988_, -1f, _e3992_);
                                                        if (_e3993_ != _e3993_) {
                                                            phi_24056_ = true;
                                                        } else {
                                                            phi_24056_ = (1f <= _e3993_);
                                                        }
                                                        let _e3997_ = phi_24056_;
                                                        let _e3998_ = select(_e3993_, 1f, _e3997_);
                                                        let _e4007_ = select(0f, _e3988_, (bitcast<f32>((bitcast<u32>(_e3988_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                        let _e4008_ = (_e4007_ * 499.99997f);
                                                        if (_e4008_ != _e4008_) {
                                                            phi_24116_ = true;
                                                        } else {
                                                            phi_24116_ = (0f >= _e4008_);
                                                        }
                                                        let _e4012_ = phi_24116_;
                                                        let _e4013_ = select(_e4008_, 0f, _e4012_);
                                                        if (_e4013_ != _e4013_) {
                                                            phi_24176_ = true;
                                                        } else {
                                                            phi_24176_ = (1f <= _e4013_);
                                                        }
                                                        let _e4017_ = phi_24176_;
                                                        let _e4018_ = select(_e4013_, 1f, _e4017_);
                                                        let _e4024_ = (_e4007_ - 0.002f);
                                                        if (_e4024_ != _e4024_) {
                                                            phi_24236_ = true;
                                                        } else {
                                                            phi_24236_ = (0f >= _e4024_);
                                                        }
                                                        let _e4028_ = phi_24236_;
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
                                                            phi_33917_ = true;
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
                                                    phi_33917_ = _e3733_;
                                                    if !(_e3921_) {
                                                        break;
                                                    }
                                                }
                                                let _e4053_ = phi_33917_;
                                                phi_35748_ = _e4053_;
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
                                                    phi_35748_ = true;
                                                    break;
                                                }
                                                aux_scratch[_e3894_] = bitcast<f32>(select(_e4056_, 0u, _e4061_));
                                                phi_34512_ = _e4053_;
                                            }
                                            let _e4065_ = phi_34512_;
                                            phi_34511_ = _e4065_;
                                        } else {
                                            phi_34511_ = _e3733_;
                                        }
                                        let _e4067_ = phi_34511_;
                                        workgroupBarrier();
                                        phi_34510_ = _e4067_;
                                    }
                                    let _e5820_ = phi_34510_;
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
                                                        phi_34506_ = true;
                                                        break;
                                                    }
                                                    let _e5849_ = lane_buf[_e5846_];
                                                    let _e5850_ = (_e5838_.member_1_ < 4u);
                                                    if _e5850_ {
                                                    } else {
                                                        phi_34506_ = true;
                                                        break;
                                                    }
                                                    local_13_[_e5838_.member_1_] = _e5849_;
                                                    let _e5854_ = (((_e5843_ + 1u) * 128u) + _e5845_);
                                                    if (_e5854_ < 2048u) {
                                                    } else {
                                                        phi_34506_ = true;
                                                        break;
                                                    }
                                                    let _e5857_ = lane_buf[_e5854_];
                                                    if _e5850_ {
                                                    } else {
                                                        phi_34506_ = true;
                                                        break;
                                                    }
                                                    local_15_[_e5838_.member_1_] = _e5857_;
                                                    let _e5861_ = (((_e5843_ + 2u) * 128u) + _e5845_);
                                                    if (_e5861_ < 2048u) {
                                                    } else {
                                                        phi_34506_ = true;
                                                        break;
                                                    }
                                                    let _e5864_ = lane_buf[_e5861_];
                                                    if _e5850_ {
                                                    } else {
                                                        phi_34506_ = true;
                                                        break;
                                                    }
                                                    local_14_[_e5838_.member_1_] = _e5864_;
                                                    let _e5868_ = (((_e5843_ + 3u) * 128u) + _e5845_);
                                                    if (_e5868_ < 2048u) {
                                                    } else {
                                                        phi_34506_ = true;
                                                        break;
                                                    }
                                                    let _e5871_ = lane_buf[_e5868_];
                                                    if _e5850_ {
                                                    } else {
                                                        phi_34506_ = true;
                                                        break;
                                                    }
                                                    local_16_[_e5838_.member_1_] = _e5871_;
                                                }
                                                phi_17531_ = _e5836_;
                                                phi_34506_ = _e5820_;
                                                if !(_e5842_) {
                                                    break;
                                                }
                                            }
                                            let _e5875_ = phi_34506_;
                                            phi_35748_ = _e5875_;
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
                                                phi_26666_ = true;
                                            } else {
                                                phi_26666_ = (0f >= _e5949_);
                                            }
                                            let _e5959_ = phi_26666_;
                                            let _e5960_ = select(_e5949_, 0f, _e5959_);
                                            let _e5961_ = (_e5951_ != _e5951_);
                                            if _e5961_ {
                                                phi_26681_ = true;
                                            } else {
                                                phi_26681_ = (0f >= _e5951_);
                                            }
                                            let _e5964_ = phi_26681_;
                                            let _e5965_ = select(_e5951_, 0f, _e5964_);
                                            let _e5966_ = (_e5953_ != _e5953_);
                                            if _e5966_ {
                                                phi_26696_ = true;
                                            } else {
                                                phi_26696_ = (0f >= _e5953_);
                                            }
                                            let _e5969_ = phi_26696_;
                                            let _e5970_ = select(_e5953_, 0f, _e5969_);
                                            let _e5971_ = (_e5955_ != _e5955_);
                                            if _e5971_ {
                                                phi_26711_ = true;
                                            } else {
                                                phi_26711_ = (0f >= _e5955_);
                                            }
                                            let _e5974_ = phi_26711_;
                                            let _e5975_ = select(_e5955_, 0f, _e5974_);
                                            if (_e5960_ != _e5960_) {
                                                phi_26726_ = true;
                                            } else {
                                                phi_26726_ = (2.5f <= _e5960_);
                                            }
                                            let _e5979_ = phi_26726_;
                                            let _e5980_ = select(_e5960_, 2.5f, _e5979_);
                                            if (_e5965_ != _e5965_) {
                                                phi_26741_ = true;
                                            } else {
                                                phi_26741_ = (2.5f <= _e5965_);
                                            }
                                            let _e5984_ = phi_26741_;
                                            let _e5985_ = select(_e5965_, 2.5f, _e5984_);
                                            if (_e5970_ != _e5970_) {
                                                phi_26756_ = true;
                                            } else {
                                                phi_26756_ = (2.5f <= _e5970_);
                                            }
                                            let _e5989_ = phi_26756_;
                                            let _e5990_ = select(_e5970_, 2.5f, _e5989_);
                                            if (_e5975_ != _e5975_) {
                                                phi_26771_ = true;
                                            } else {
                                                phi_26771_ = (2.5f <= _e5975_);
                                            }
                                            let _e5994_ = phi_26771_;
                                            let _e5995_ = select(_e5975_, 2.5f, _e5994_);
                                            let _e6009_ = select(0f, _e465_.x, (bitcast<f32>((bitcast<u32>(_e465_.x) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e6011_ = select(0f, _e465_.y, (bitcast<f32>((bitcast<u32>(_e465_.y) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e6013_ = select(0f, _e465_.z, (bitcast<f32>((bitcast<u32>(_e465_.z) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e6015_ = select(0f, _e465_.w, (bitcast<f32>((bitcast<u32>(_e465_.w) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e6016_ = (_e6009_ != _e6009_);
                                            if _e6016_ {
                                                phi_26786_ = true;
                                            } else {
                                                phi_26786_ = (0f >= _e6009_);
                                            }
                                            let _e6019_ = phi_26786_;
                                            let _e6020_ = select(_e6009_, 0f, _e6019_);
                                            let _e6021_ = (_e6011_ != _e6011_);
                                            if _e6021_ {
                                                phi_26801_ = true;
                                            } else {
                                                phi_26801_ = (0f >= _e6011_);
                                            }
                                            let _e6024_ = phi_26801_;
                                            let _e6025_ = select(_e6011_, 0f, _e6024_);
                                            let _e6026_ = (_e6013_ != _e6013_);
                                            if _e6026_ {
                                                phi_26816_ = true;
                                            } else {
                                                phi_26816_ = (0f >= _e6013_);
                                            }
                                            let _e6029_ = phi_26816_;
                                            let _e6030_ = select(_e6013_, 0f, _e6029_);
                                            let _e6031_ = (_e6015_ != _e6015_);
                                            if _e6031_ {
                                                phi_26831_ = true;
                                            } else {
                                                phi_26831_ = (0f >= _e6015_);
                                            }
                                            let _e6034_ = phi_26831_;
                                            let _e6035_ = select(_e6015_, 0f, _e6034_);
                                            if (_e6020_ != _e6020_) {
                                                phi_26846_ = true;
                                            } else {
                                                phi_26846_ = (2.5f <= _e6020_);
                                            }
                                            let _e6039_ = phi_26846_;
                                            let _e6040_ = select(_e6020_, 2.5f, _e6039_);
                                            if (_e6025_ != _e6025_) {
                                                phi_26861_ = true;
                                            } else {
                                                phi_26861_ = (2.5f <= _e6025_);
                                            }
                                            let _e6044_ = phi_26861_;
                                            let _e6045_ = select(_e6025_, 2.5f, _e6044_);
                                            if (_e6030_ != _e6030_) {
                                                phi_26876_ = true;
                                            } else {
                                                phi_26876_ = (2.5f <= _e6030_);
                                            }
                                            let _e6049_ = phi_26876_;
                                            let _e6050_ = select(_e6030_, 2.5f, _e6049_);
                                            if (_e6035_ != _e6035_) {
                                                phi_26891_ = true;
                                            } else {
                                                phi_26891_ = (2.5f <= _e6035_);
                                            }
                                            let _e6054_ = phi_26891_;
                                            let _e6055_ = select(_e6035_, 2.5f, _e6054_);
                                            let _e6069_ = select(0f, _e472_.x, (bitcast<f32>((bitcast<u32>(_e472_.x) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e6071_ = select(0f, _e472_.y, (bitcast<f32>((bitcast<u32>(_e472_.y) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e6073_ = select(0f, _e472_.z, (bitcast<f32>((bitcast<u32>(_e472_.z) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e6075_ = select(0f, _e472_.w, (bitcast<f32>((bitcast<u32>(_e472_.w) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e6076_ = (_e6069_ != _e6069_);
                                            if _e6076_ {
                                                phi_26906_ = true;
                                            } else {
                                                phi_26906_ = (0f >= _e6069_);
                                            }
                                            let _e6079_ = phi_26906_;
                                            let _e6080_ = select(_e6069_, 0f, _e6079_);
                                            let _e6081_ = (_e6071_ != _e6071_);
                                            if _e6081_ {
                                                phi_26921_ = true;
                                            } else {
                                                phi_26921_ = (0f >= _e6071_);
                                            }
                                            let _e6084_ = phi_26921_;
                                            let _e6085_ = select(_e6071_, 0f, _e6084_);
                                            let _e6086_ = (_e6073_ != _e6073_);
                                            if _e6086_ {
                                                phi_26936_ = true;
                                            } else {
                                                phi_26936_ = (0f >= _e6073_);
                                            }
                                            let _e6089_ = phi_26936_;
                                            let _e6090_ = select(_e6073_, 0f, _e6089_);
                                            let _e6091_ = (_e6075_ != _e6075_);
                                            if _e6091_ {
                                                phi_26951_ = true;
                                            } else {
                                                phi_26951_ = (0f >= _e6075_);
                                            }
                                            let _e6094_ = phi_26951_;
                                            let _e6095_ = select(_e6075_, 0f, _e6094_);
                                            if (_e6080_ != _e6080_) {
                                                phi_26966_ = true;
                                            } else {
                                                phi_26966_ = (1000000000000f <= _e6080_);
                                            }
                                            let _e6099_ = phi_26966_;
                                            if (_e6085_ != _e6085_) {
                                                phi_26981_ = true;
                                            } else {
                                                phi_26981_ = (1000000000000f <= _e6085_);
                                            }
                                            let _e6104_ = phi_26981_;
                                            if (_e6090_ != _e6090_) {
                                                phi_26996_ = true;
                                            } else {
                                                phi_26996_ = (1000000000000f <= _e6090_);
                                            }
                                            let _e6109_ = phi_26996_;
                                            if (_e6095_ != _e6095_) {
                                                phi_27011_ = true;
                                            } else {
                                                phi_27011_ = (1000000000000f <= _e6095_);
                                            }
                                            let _e6114_ = phi_27011_;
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
                                                phi_27026_ = true;
                                            } else {
                                                phi_27026_ = (1000f <= _e6150_);
                                            }
                                            let _e6163_ = phi_27026_;
                                            let _e6164_ = select(_e6150_, 1000f, _e6163_);
                                            if (_e6153_ != _e6153_) {
                                                phi_27041_ = true;
                                            } else {
                                                phi_27041_ = (1000f <= _e6153_);
                                            }
                                            let _e6168_ = phi_27041_;
                                            let _e6169_ = select(_e6153_, 1000f, _e6168_);
                                            if (_e6156_ != _e6156_) {
                                                phi_27056_ = true;
                                            } else {
                                                phi_27056_ = (1000f <= _e6156_);
                                            }
                                            let _e6173_ = phi_27056_;
                                            let _e6174_ = select(_e6156_, 1000f, _e6173_);
                                            if (_e6159_ != _e6159_) {
                                                phi_27071_ = true;
                                            } else {
                                                phi_27071_ = (1000f <= _e6159_);
                                            }
                                            let _e6178_ = phi_27071_;
                                            let _e6179_ = select(_e6159_, 1000f, _e6178_);
                                            let _e6180_ = (_e6164_ * _e6164_);
                                            let _e6181_ = (_e6169_ * _e6169_);
                                            let _e6182_ = (_e6174_ * _e6174_);
                                            let _e6183_ = (_e6179_ * _e6179_);
                                            if (_e6180_ != _e6180_) {
                                                phi_27086_ = true;
                                            } else {
                                                phi_27086_ = (1000000f <= _e6180_);
                                            }
                                            let _e6187_ = phi_27086_;
                                            if (_e6181_ != _e6181_) {
                                                phi_27101_ = true;
                                            } else {
                                                phi_27101_ = (1000000f <= _e6181_);
                                            }
                                            let _e6192_ = phi_27101_;
                                            if (_e6182_ != _e6182_) {
                                                phi_27116_ = true;
                                            } else {
                                                phi_27116_ = (1000000f <= _e6182_);
                                            }
                                            let _e6197_ = phi_27116_;
                                            if (_e6183_ != _e6183_) {
                                                phi_27131_ = true;
                                            } else {
                                                phi_27131_ = (1000000f <= _e6183_);
                                            }
                                            let _e6202_ = phi_27131_;
                                            let _e6204_ = (select(_e6080_, 1000000000000f, _e6099_) * select(_e6180_, 1000000f, _e6187_));
                                            let _e6205_ = (select(_e6085_, 1000000000000f, _e6104_) * select(_e6181_, 1000000f, _e6192_));
                                            let _e6206_ = (select(_e6090_, 1000000000000f, _e6109_) * select(_e6182_, 1000000f, _e6197_));
                                            let _e6207_ = (select(_e6095_, 1000000000000f, _e6114_) * select(_e6183_, 1000000f, _e6202_));
                                            if (_e6204_ != _e6204_) {
                                                phi_27146_ = true;
                                            } else {
                                                phi_27146_ = (1000000000000f <= _e6204_);
                                            }
                                            let _e6211_ = phi_27146_;
                                            let _e6212_ = select(_e6204_, 1000000000000f, _e6211_);
                                            if (_e6205_ != _e6205_) {
                                                phi_27161_ = true;
                                            } else {
                                                phi_27161_ = (1000000000000f <= _e6205_);
                                            }
                                            let _e6216_ = phi_27161_;
                                            let _e6217_ = select(_e6205_, 1000000000000f, _e6216_);
                                            if (_e6206_ != _e6206_) {
                                                phi_27176_ = true;
                                            } else {
                                                phi_27176_ = (1000000000000f <= _e6206_);
                                            }
                                            let _e6221_ = phi_27176_;
                                            let _e6222_ = select(_e6206_, 1000000000000f, _e6221_);
                                            if (_e6207_ != _e6207_) {
                                                phi_27191_ = true;
                                            } else {
                                                phi_27191_ = (1000000000000f <= _e6207_);
                                            }
                                            let _e6226_ = phi_27191_;
                                            let _e6227_ = select(_e6207_, 1000000000000f, _e6226_);
                                            let _e6228_ = (_e5980_ != _e5980_);
                                            if _e6228_ {
                                                phi_27206_ = true;
                                            } else {
                                                phi_27206_ = (_e6040_ <= _e5980_);
                                            }
                                            let _e6231_ = phi_27206_;
                                            let _e6232_ = select(_e5980_, _e6040_, _e6231_);
                                            let _e6233_ = (_e5985_ != _e5985_);
                                            if _e6233_ {
                                                phi_27221_ = true;
                                            } else {
                                                phi_27221_ = (_e6045_ <= _e5985_);
                                            }
                                            let _e6236_ = phi_27221_;
                                            let _e6237_ = select(_e5985_, _e6045_, _e6236_);
                                            let _e6238_ = (_e5990_ != _e5990_);
                                            if _e6238_ {
                                                phi_27236_ = true;
                                            } else {
                                                phi_27236_ = (_e6050_ <= _e5990_);
                                            }
                                            let _e6241_ = phi_27236_;
                                            let _e6242_ = select(_e5990_, _e6050_, _e6241_);
                                            let _e6243_ = (_e5995_ != _e5995_);
                                            if _e6243_ {
                                                phi_27251_ = true;
                                            } else {
                                                phi_27251_ = (_e6055_ <= _e5995_);
                                            }
                                            let _e6246_ = phi_27251_;
                                            let _e6247_ = select(_e5995_, _e6055_, _e6246_);
                                            if _e6228_ {
                                                phi_27266_ = true;
                                            } else {
                                                phi_27266_ = (_e6040_ >= _e5980_);
                                            }
                                            let _e6250_ = phi_27266_;
                                            let _e6251_ = select(_e5980_, _e6040_, _e6250_);
                                            if _e6233_ {
                                                phi_27281_ = true;
                                            } else {
                                                phi_27281_ = (_e6045_ >= _e5985_);
                                            }
                                            let _e6254_ = phi_27281_;
                                            let _e6255_ = select(_e5985_, _e6045_, _e6254_);
                                            if _e6238_ {
                                                phi_27296_ = true;
                                            } else {
                                                phi_27296_ = (_e6050_ >= _e5990_);
                                            }
                                            let _e6258_ = phi_27296_;
                                            let _e6259_ = select(_e5990_, _e6050_, _e6258_);
                                            if _e6243_ {
                                                phi_27311_ = true;
                                            } else {
                                                phi_27311_ = (_e6055_ >= _e5995_);
                                            }
                                            let _e6262_ = phi_27311_;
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
                                                phi_27326_ = true;
                                            } else {
                                                phi_27326_ = (_e6232_ >= _e6320_);
                                            }
                                            let _e6327_ = phi_27326_;
                                            let _e6328_ = select(_e6320_, _e6232_, _e6327_);
                                            if (_e6321_ != _e6321_) {
                                                phi_27341_ = true;
                                            } else {
                                                phi_27341_ = (_e6237_ >= _e6321_);
                                            }
                                            let _e6332_ = phi_27341_;
                                            let _e6333_ = select(_e6321_, _e6237_, _e6332_);
                                            if (_e6322_ != _e6322_) {
                                                phi_27356_ = true;
                                            } else {
                                                phi_27356_ = (_e6242_ >= _e6322_);
                                            }
                                            let _e6337_ = phi_27356_;
                                            let _e6338_ = select(_e6322_, _e6242_, _e6337_);
                                            if (_e6323_ != _e6323_) {
                                                phi_27371_ = true;
                                            } else {
                                                phi_27371_ = (_e6247_ >= _e6323_);
                                            }
                                            let _e6342_ = phi_27371_;
                                            let _e6343_ = select(_e6323_, _e6247_, _e6342_);
                                            if (_e6328_ != _e6328_) {
                                                phi_27386_ = true;
                                            } else {
                                                phi_27386_ = (_e6251_ <= _e6328_);
                                            }
                                            let _e6347_ = phi_27386_;
                                            if (_e6333_ != _e6333_) {
                                                phi_27401_ = true;
                                            } else {
                                                phi_27401_ = (_e6255_ <= _e6333_);
                                            }
                                            let _e6352_ = phi_27401_;
                                            if (_e6338_ != _e6338_) {
                                                phi_27416_ = true;
                                            } else {
                                                phi_27416_ = (_e6259_ <= _e6338_);
                                            }
                                            let _e6357_ = phi_27416_;
                                            if (_e6343_ != _e6343_) {
                                                phi_27431_ = true;
                                            } else {
                                                phi_27431_ = (_e6263_ <= _e6343_);
                                            }
                                            let _e6362_ = phi_27431_;
                                            let _e6365_ = select(select(_e6328_, _e6251_, _e6347_), _e5980_, (_e6212_ <= 0f));
                                            let _e6367_ = select(select(_e6333_, _e6255_, _e6352_), _e5985_, (_e6217_ <= 0f));
                                            let _e6369_ = select(select(_e6338_, _e6259_, _e6357_), _e5990_, (_e6222_ <= 0f));
                                            let _e6371_ = select(select(_e6343_, _e6263_, _e6362_), _e5995_, (_e6227_ <= 0f));
                                            if _e5956_ {
                                                phi_27446_ = true;
                                            } else {
                                                phi_27446_ = (0f >= _e5949_);
                                            }
                                            let _e6376_ = phi_27446_;
                                            let _e6377_ = select(_e5949_, 0f, _e6376_);
                                            if _e5961_ {
                                                phi_27461_ = true;
                                            } else {
                                                phi_27461_ = (0f >= _e5951_);
                                            }
                                            let _e6380_ = phi_27461_;
                                            let _e6381_ = select(_e5951_, 0f, _e6380_);
                                            if _e5966_ {
                                                phi_27476_ = true;
                                            } else {
                                                phi_27476_ = (0f >= _e5953_);
                                            }
                                            let _e6384_ = phi_27476_;
                                            let _e6385_ = select(_e5953_, 0f, _e6384_);
                                            if _e5971_ {
                                                phi_27491_ = true;
                                            } else {
                                                phi_27491_ = (0f >= _e5955_);
                                            }
                                            let _e6388_ = phi_27491_;
                                            let _e6389_ = select(_e5955_, 0f, _e6388_);
                                            if (_e6377_ != _e6377_) {
                                                phi_27506_ = true;
                                            } else {
                                                phi_27506_ = (2.5f <= _e6377_);
                                            }
                                            let _e6393_ = phi_27506_;
                                            let _e6394_ = select(_e6377_, 2.5f, _e6393_);
                                            if (_e6381_ != _e6381_) {
                                                phi_27521_ = true;
                                            } else {
                                                phi_27521_ = (2.5f <= _e6381_);
                                            }
                                            let _e6398_ = phi_27521_;
                                            let _e6399_ = select(_e6381_, 2.5f, _e6398_);
                                            if (_e6385_ != _e6385_) {
                                                phi_27536_ = true;
                                            } else {
                                                phi_27536_ = (2.5f <= _e6385_);
                                            }
                                            let _e6403_ = phi_27536_;
                                            let _e6404_ = select(_e6385_, 2.5f, _e6403_);
                                            if (_e6389_ != _e6389_) {
                                                phi_27551_ = true;
                                            } else {
                                                phi_27551_ = (2.5f <= _e6389_);
                                            }
                                            let _e6408_ = phi_27551_;
                                            let _e6409_ = select(_e6389_, 2.5f, _e6408_);
                                            if _e6016_ {
                                                phi_27566_ = true;
                                            } else {
                                                phi_27566_ = (0f >= _e6009_);
                                            }
                                            let _e6412_ = phi_27566_;
                                            let _e6413_ = select(_e6009_, 0f, _e6412_);
                                            if _e6021_ {
                                                phi_27581_ = true;
                                            } else {
                                                phi_27581_ = (0f >= _e6011_);
                                            }
                                            let _e6416_ = phi_27581_;
                                            let _e6417_ = select(_e6011_, 0f, _e6416_);
                                            if _e6026_ {
                                                phi_27596_ = true;
                                            } else {
                                                phi_27596_ = (0f >= _e6013_);
                                            }
                                            let _e6420_ = phi_27596_;
                                            let _e6421_ = select(_e6013_, 0f, _e6420_);
                                            if _e6031_ {
                                                phi_27611_ = true;
                                            } else {
                                                phi_27611_ = (0f >= _e6015_);
                                            }
                                            let _e6424_ = phi_27611_;
                                            let _e6425_ = select(_e6015_, 0f, _e6424_);
                                            if (_e6413_ != _e6413_) {
                                                phi_27626_ = true;
                                            } else {
                                                phi_27626_ = (2.5f <= _e6413_);
                                            }
                                            let _e6429_ = phi_27626_;
                                            let _e6430_ = select(_e6413_, 2.5f, _e6429_);
                                            if (_e6417_ != _e6417_) {
                                                phi_27641_ = true;
                                            } else {
                                                phi_27641_ = (2.5f <= _e6417_);
                                            }
                                            let _e6434_ = phi_27641_;
                                            let _e6435_ = select(_e6417_, 2.5f, _e6434_);
                                            if (_e6421_ != _e6421_) {
                                                phi_27656_ = true;
                                            } else {
                                                phi_27656_ = (2.5f <= _e6421_);
                                            }
                                            let _e6439_ = phi_27656_;
                                            let _e6440_ = select(_e6421_, 2.5f, _e6439_);
                                            if (_e6425_ != _e6425_) {
                                                phi_27671_ = true;
                                            } else {
                                                phi_27671_ = (2.5f <= _e6425_);
                                            }
                                            let _e6444_ = phi_27671_;
                                            let _e6445_ = select(_e6425_, 2.5f, _e6444_);
                                            if _e6076_ {
                                                phi_27686_ = true;
                                            } else {
                                                phi_27686_ = (0f >= _e6069_);
                                            }
                                            let _e6448_ = phi_27686_;
                                            let _e6449_ = select(_e6069_, 0f, _e6448_);
                                            if _e6081_ {
                                                phi_27701_ = true;
                                            } else {
                                                phi_27701_ = (0f >= _e6071_);
                                            }
                                            let _e6452_ = phi_27701_;
                                            let _e6453_ = select(_e6071_, 0f, _e6452_);
                                            if _e6086_ {
                                                phi_27716_ = true;
                                            } else {
                                                phi_27716_ = (0f >= _e6073_);
                                            }
                                            let _e6456_ = phi_27716_;
                                            let _e6457_ = select(_e6073_, 0f, _e6456_);
                                            if _e6091_ {
                                                phi_27731_ = true;
                                            } else {
                                                phi_27731_ = (0f >= _e6075_);
                                            }
                                            let _e6460_ = phi_27731_;
                                            let _e6461_ = select(_e6075_, 0f, _e6460_);
                                            if (_e6449_ != _e6449_) {
                                                phi_27746_ = true;
                                            } else {
                                                phi_27746_ = (1000000000000f <= _e6449_);
                                            }
                                            let _e6465_ = phi_27746_;
                                            if (_e6453_ != _e6453_) {
                                                phi_27761_ = true;
                                            } else {
                                                phi_27761_ = (1000000000000f <= _e6453_);
                                            }
                                            let _e6470_ = phi_27761_;
                                            if (_e6457_ != _e6457_) {
                                                phi_27776_ = true;
                                            } else {
                                                phi_27776_ = (1000000000000f <= _e6457_);
                                            }
                                            let _e6475_ = phi_27776_;
                                            if (_e6461_ != _e6461_) {
                                                phi_27791_ = true;
                                            } else {
                                                phi_27791_ = (1000000000000f <= _e6461_);
                                            }
                                            let _e6480_ = phi_27791_;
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
                                                phi_27806_ = true;
                                            } else {
                                                phi_27806_ = (1000f <= _e6516_);
                                            }
                                            let _e6529_ = phi_27806_;
                                            let _e6530_ = select(_e6516_, 1000f, _e6529_);
                                            if (_e6519_ != _e6519_) {
                                                phi_27821_ = true;
                                            } else {
                                                phi_27821_ = (1000f <= _e6519_);
                                            }
                                            let _e6534_ = phi_27821_;
                                            let _e6535_ = select(_e6519_, 1000f, _e6534_);
                                            if (_e6522_ != _e6522_) {
                                                phi_27836_ = true;
                                            } else {
                                                phi_27836_ = (1000f <= _e6522_);
                                            }
                                            let _e6539_ = phi_27836_;
                                            let _e6540_ = select(_e6522_, 1000f, _e6539_);
                                            if (_e6525_ != _e6525_) {
                                                phi_27851_ = true;
                                            } else {
                                                phi_27851_ = (1000f <= _e6525_);
                                            }
                                            let _e6544_ = phi_27851_;
                                            let _e6545_ = select(_e6525_, 1000f, _e6544_);
                                            let _e6546_ = (_e6530_ * _e6530_);
                                            let _e6547_ = (_e6535_ * _e6535_);
                                            let _e6548_ = (_e6540_ * _e6540_);
                                            let _e6549_ = (_e6545_ * _e6545_);
                                            if (_e6546_ != _e6546_) {
                                                phi_27866_ = true;
                                            } else {
                                                phi_27866_ = (1000000f <= _e6546_);
                                            }
                                            let _e6553_ = phi_27866_;
                                            if (_e6547_ != _e6547_) {
                                                phi_27881_ = true;
                                            } else {
                                                phi_27881_ = (1000000f <= _e6547_);
                                            }
                                            let _e6558_ = phi_27881_;
                                            if (_e6548_ != _e6548_) {
                                                phi_27896_ = true;
                                            } else {
                                                phi_27896_ = (1000000f <= _e6548_);
                                            }
                                            let _e6563_ = phi_27896_;
                                            if (_e6549_ != _e6549_) {
                                                phi_27911_ = true;
                                            } else {
                                                phi_27911_ = (1000000f <= _e6549_);
                                            }
                                            let _e6568_ = phi_27911_;
                                            let _e6570_ = (select(_e6449_, 1000000000000f, _e6465_) * select(_e6546_, 1000000f, _e6553_));
                                            let _e6571_ = (select(_e6453_, 1000000000000f, _e6470_) * select(_e6547_, 1000000f, _e6558_));
                                            let _e6572_ = (select(_e6457_, 1000000000000f, _e6475_) * select(_e6548_, 1000000f, _e6563_));
                                            let _e6573_ = (select(_e6461_, 1000000000000f, _e6480_) * select(_e6549_, 1000000f, _e6568_));
                                            if (_e6570_ != _e6570_) {
                                                phi_27926_ = true;
                                            } else {
                                                phi_27926_ = (1000000000000f <= _e6570_);
                                            }
                                            let _e6577_ = phi_27926_;
                                            let _e6578_ = select(_e6570_, 1000000000000f, _e6577_);
                                            if (_e6571_ != _e6571_) {
                                                phi_27941_ = true;
                                            } else {
                                                phi_27941_ = (1000000000000f <= _e6571_);
                                            }
                                            let _e6582_ = phi_27941_;
                                            let _e6583_ = select(_e6571_, 1000000000000f, _e6582_);
                                            if (_e6572_ != _e6572_) {
                                                phi_27956_ = true;
                                            } else {
                                                phi_27956_ = (1000000000000f <= _e6572_);
                                            }
                                            let _e6587_ = phi_27956_;
                                            let _e6588_ = select(_e6572_, 1000000000000f, _e6587_);
                                            if (_e6573_ != _e6573_) {
                                                phi_27971_ = true;
                                            } else {
                                                phi_27971_ = (1000000000000f <= _e6573_);
                                            }
                                            let _e6592_ = phi_27971_;
                                            let _e6593_ = select(_e6573_, 1000000000000f, _e6592_);
                                            let _e6594_ = (_e6394_ != _e6394_);
                                            if _e6594_ {
                                                phi_27986_ = true;
                                            } else {
                                                phi_27986_ = (_e6430_ <= _e6394_);
                                            }
                                            let _e6597_ = phi_27986_;
                                            let _e6598_ = select(_e6394_, _e6430_, _e6597_);
                                            let _e6599_ = (_e6399_ != _e6399_);
                                            if _e6599_ {
                                                phi_28001_ = true;
                                            } else {
                                                phi_28001_ = (_e6435_ <= _e6399_);
                                            }
                                            let _e6602_ = phi_28001_;
                                            let _e6603_ = select(_e6399_, _e6435_, _e6602_);
                                            let _e6604_ = (_e6404_ != _e6404_);
                                            if _e6604_ {
                                                phi_28016_ = true;
                                            } else {
                                                phi_28016_ = (_e6440_ <= _e6404_);
                                            }
                                            let _e6607_ = phi_28016_;
                                            let _e6608_ = select(_e6404_, _e6440_, _e6607_);
                                            let _e6609_ = (_e6409_ != _e6409_);
                                            if _e6609_ {
                                                phi_28031_ = true;
                                            } else {
                                                phi_28031_ = (_e6445_ <= _e6409_);
                                            }
                                            let _e6612_ = phi_28031_;
                                            let _e6613_ = select(_e6409_, _e6445_, _e6612_);
                                            if _e6594_ {
                                                phi_28046_ = true;
                                            } else {
                                                phi_28046_ = (_e6430_ >= _e6394_);
                                            }
                                            let _e6616_ = phi_28046_;
                                            let _e6617_ = select(_e6394_, _e6430_, _e6616_);
                                            if _e6599_ {
                                                phi_28061_ = true;
                                            } else {
                                                phi_28061_ = (_e6435_ >= _e6399_);
                                            }
                                            let _e6620_ = phi_28061_;
                                            let _e6621_ = select(_e6399_, _e6435_, _e6620_);
                                            if _e6604_ {
                                                phi_28076_ = true;
                                            } else {
                                                phi_28076_ = (_e6440_ >= _e6404_);
                                            }
                                            let _e6624_ = phi_28076_;
                                            let _e6625_ = select(_e6404_, _e6440_, _e6624_);
                                            if _e6609_ {
                                                phi_28091_ = true;
                                            } else {
                                                phi_28091_ = (_e6445_ >= _e6409_);
                                            }
                                            let _e6628_ = phi_28091_;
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
                                                phi_28106_ = true;
                                            } else {
                                                phi_28106_ = (_e6598_ >= _e6686_);
                                            }
                                            let _e6693_ = phi_28106_;
                                            let _e6694_ = select(_e6686_, _e6598_, _e6693_);
                                            if (_e6687_ != _e6687_) {
                                                phi_28121_ = true;
                                            } else {
                                                phi_28121_ = (_e6603_ >= _e6687_);
                                            }
                                            let _e6698_ = phi_28121_;
                                            let _e6699_ = select(_e6687_, _e6603_, _e6698_);
                                            if (_e6688_ != _e6688_) {
                                                phi_28136_ = true;
                                            } else {
                                                phi_28136_ = (_e6608_ >= _e6688_);
                                            }
                                            let _e6703_ = phi_28136_;
                                            let _e6704_ = select(_e6688_, _e6608_, _e6703_);
                                            if (_e6689_ != _e6689_) {
                                                phi_28151_ = true;
                                            } else {
                                                phi_28151_ = (_e6613_ >= _e6689_);
                                            }
                                            let _e6708_ = phi_28151_;
                                            let _e6709_ = select(_e6689_, _e6613_, _e6708_);
                                            if (_e6694_ != _e6694_) {
                                                phi_28166_ = true;
                                            } else {
                                                phi_28166_ = (_e6617_ <= _e6694_);
                                            }
                                            let _e6713_ = phi_28166_;
                                            if (_e6699_ != _e6699_) {
                                                phi_28181_ = true;
                                            } else {
                                                phi_28181_ = (_e6621_ <= _e6699_);
                                            }
                                            let _e6718_ = phi_28181_;
                                            if (_e6704_ != _e6704_) {
                                                phi_28196_ = true;
                                            } else {
                                                phi_28196_ = (_e6625_ <= _e6704_);
                                            }
                                            let _e6723_ = phi_28196_;
                                            if (_e6709_ != _e6709_) {
                                                phi_28211_ = true;
                                            } else {
                                                phi_28211_ = (_e6629_ <= _e6709_);
                                            }
                                            let _e6728_ = phi_28211_;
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
                                                phi_28226_ = true;
                                            } else {
                                                phi_28226_ = (-4096f >= _e6769_);
                                            }
                                            let _e6779_ = phi_28226_;
                                            let _e6780_ = select(_e6769_, -4096f, _e6779_);
                                            if (_e6771_ != _e6771_) {
                                                phi_28241_ = true;
                                            } else {
                                                phi_28241_ = (-4096f >= _e6771_);
                                            }
                                            let _e6784_ = phi_28241_;
                                            let _e6785_ = select(_e6771_, -4096f, _e6784_);
                                            if (_e6773_ != _e6773_) {
                                                phi_28256_ = true;
                                            } else {
                                                phi_28256_ = (-4096f >= _e6773_);
                                            }
                                            let _e6789_ = phi_28256_;
                                            let _e6790_ = select(_e6773_, -4096f, _e6789_);
                                            if (_e6775_ != _e6775_) {
                                                phi_28271_ = true;
                                            } else {
                                                phi_28271_ = (-4096f >= _e6775_);
                                            }
                                            let _e6794_ = phi_28271_;
                                            let _e6795_ = select(_e6775_, -4096f, _e6794_);
                                            if (_e6780_ != _e6780_) {
                                                phi_28286_ = true;
                                            } else {
                                                phi_28286_ = (4096f <= _e6780_);
                                            }
                                            let _e6799_ = phi_28286_;
                                            let _e6800_ = select(_e6780_, 4096f, _e6799_);
                                            if (_e6785_ != _e6785_) {
                                                phi_28301_ = true;
                                            } else {
                                                phi_28301_ = (4096f <= _e6785_);
                                            }
                                            let _e6804_ = phi_28301_;
                                            let _e6805_ = select(_e6785_, 4096f, _e6804_);
                                            if (_e6790_ != _e6790_) {
                                                phi_28316_ = true;
                                            } else {
                                                phi_28316_ = (4096f <= _e6790_);
                                            }
                                            let _e6809_ = phi_28316_;
                                            let _e6810_ = select(_e6790_, 4096f, _e6809_);
                                            if (_e6795_ != _e6795_) {
                                                phi_28331_ = true;
                                            } else {
                                                phi_28331_ = (4096f <= _e6795_);
                                            }
                                            let _e6814_ = phi_28331_;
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
                                                phi_28346_ = true;
                                            } else {
                                                phi_28346_ = (-4096f >= _e6847_);
                                            }
                                            let _e6857_ = phi_28346_;
                                            let _e6858_ = select(_e6847_, -4096f, _e6857_);
                                            if (_e6849_ != _e6849_) {
                                                phi_28361_ = true;
                                            } else {
                                                phi_28361_ = (-4096f >= _e6849_);
                                            }
                                            let _e6862_ = phi_28361_;
                                            let _e6863_ = select(_e6849_, -4096f, _e6862_);
                                            if (_e6851_ != _e6851_) {
                                                phi_28376_ = true;
                                            } else {
                                                phi_28376_ = (-4096f >= _e6851_);
                                            }
                                            let _e6867_ = phi_28376_;
                                            let _e6868_ = select(_e6851_, -4096f, _e6867_);
                                            if (_e6853_ != _e6853_) {
                                                phi_28391_ = true;
                                            } else {
                                                phi_28391_ = (-4096f >= _e6853_);
                                            }
                                            let _e6872_ = phi_28391_;
                                            let _e6873_ = select(_e6853_, -4096f, _e6872_);
                                            if (_e6858_ != _e6858_) {
                                                phi_28406_ = true;
                                            } else {
                                                phi_28406_ = (4096f <= _e6858_);
                                            }
                                            let _e6877_ = phi_28406_;
                                            let _e6878_ = select(_e6858_, 4096f, _e6877_);
                                            if (_e6863_ != _e6863_) {
                                                phi_28421_ = true;
                                            } else {
                                                phi_28421_ = (4096f <= _e6863_);
                                            }
                                            let _e6882_ = phi_28421_;
                                            let _e6883_ = select(_e6863_, 4096f, _e6882_);
                                            if (_e6868_ != _e6868_) {
                                                phi_28436_ = true;
                                            } else {
                                                phi_28436_ = (4096f <= _e6868_);
                                            }
                                            let _e6887_ = phi_28436_;
                                            let _e6888_ = select(_e6868_, 4096f, _e6887_);
                                            if (_e6873_ != _e6873_) {
                                                phi_28451_ = true;
                                            } else {
                                                phi_28451_ = (4096f <= _e6873_);
                                            }
                                            let _e6892_ = phi_28451_;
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
                                                        phi_34515_ = true;
                                                        break;
                                                    }
                                                    let _e6921_ = local_17_[_e6914_.member_1_];
                                                    let _e6923_ = ((_e6914_.member_1_ * 128u) + _e197_);
                                                    if (_e6923_ < 1536u) {
                                                    } else {
                                                        phi_34515_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e6923_] = _e6921_;
                                                    if _e6919_ {
                                                    } else {
                                                        phi_34515_ = true;
                                                        break;
                                                    }
                                                    let _e6927_ = local_18_[_e6914_.member_1_];
                                                    let _e6930_ = (((4u + _e6914_.member_1_) * 128u) + _e197_);
                                                    if (_e6930_ < 1536u) {
                                                    } else {
                                                        phi_34515_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e6930_] = _e6927_;
                                                }
                                                phi_18559_ = _e6912_;
                                                phi_34515_ = _e5875_;
                                                if !(_e6918_) {
                                                    break;
                                                }
                                            }
                                            let _e6935_ = phi_34515_;
                                            phi_35748_ = _e6935_;
                                            if _e6935_ {
                                                break;
                                            }
                                            phi_34820_ = _e6935_;
                                            phi_18622_ = type_32_(array<f32, 4>(_e6878_, _e6883_, _e6888_, _e6893_));
                                            phi_18623_ = type_32_(array<f32, 4>(_e6800_, _e6805_, _e6810_, _e6815_));
                                            phi_18624_ = type_32_(array<f32, 4>(_e6731_, _e6733_, _e6735_, _e6737_));
                                            phi_18625_ = type_32_(array<f32, 4>(_e6365_, _e6367_, _e6369_, _e6371_));
                                            phi_18626_ = type_32_(array<f32, 4>(_e5883_[0], _e5883_[1], _e5883_[2], _e5883_[3]));
                                            phi_18627_ = type_32_(array<f32, 4>(_e5876_[0], _e5876_[1], _e5876_[2], _e5876_[3]));
                                            phi_18628_ = type_32_(array<f32, 4>(_e5926_, _e5928_, _e5930_, _e5932_));
                                            phi_18629_ = type_32_(array<f32, 4>(_e5913_, _e5915_, _e5917_, _e5919_));
                                        } else {
                                            phi_34820_ = _e5820_;
                                            phi_18622_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                            phi_18623_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                            phi_18624_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                            phi_18625_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                            phi_18626_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                            phi_18627_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                            phi_18628_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                            phi_18629_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                        }
                                        let _e6937_ = phi_34820_;
                                        let _e6939_ = phi_18622_;
                                        let _e6941_ = phi_18623_;
                                        let _e6943_ = phi_18624_;
                                        let _e6945_ = phi_18625_;
                                        let _e6947_ = phi_18626_;
                                        let _e6949_ = phi_18627_;
                                        let _e6951_ = phi_18628_;
                                        let _e6953_ = phi_18629_;
                                        phi_34819_ = _e6937_;
                                        phi_18630_ = _e6939_;
                                        phi_18631_ = _e6941_;
                                        phi_18632_ = _e6943_;
                                        phi_18633_ = _e6945_;
                                        phi_18634_ = _e6947_;
                                        phi_18635_ = _e6949_;
                                        phi_18636_ = _e6951_;
                                        phi_18637_ = _e6953_;
                                    } else {
                                        phi_34819_ = _e5820_;
                                        phi_18630_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                        phi_18631_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                        phi_18632_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                        phi_18633_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                        phi_18634_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                        phi_18635_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                        phi_18636_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                        phi_18637_ = type_32_(array<f32, 4>(0f, 0f, 0f, 0f));
                                    }
                                    let _e6955_ = phi_34819_;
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
                                                            phi_34821_ = true;
                                                            break;
                                                        }
                                                        let _e7036_ = aux_scratch[_e7033_];
                                                        let _e7037_ = (_e7028_.member_1_ < 4u);
                                                        if _e7037_ {
                                                        } else {
                                                            phi_34821_ = true;
                                                            break;
                                                        }
                                                        local_19_[_e7028_.member_1_] = _e7036_;
                                                        let _e7039_ = (28u + _e7028_.member_1_);
                                                        if (_e7039_ < 256u) {
                                                        } else {
                                                            phi_34821_ = true;
                                                            break;
                                                        }
                                                        let _e7042_ = aux_scratch[_e7039_];
                                                        if _e7037_ {
                                                        } else {
                                                            phi_34821_ = true;
                                                            break;
                                                        }
                                                        local_20_[_e7028_.member_1_] = _e7042_;
                                                    }
                                                    phi_18651_ = _e7026_;
                                                    phi_34821_ = _e6955_;
                                                    if !(_e7032_) {
                                                        break;
                                                    }
                                                }
                                                let _e7046_ = phi_34821_;
                                                phi_35748_ = _e7046_;
                                                if _e7046_ {
                                                    break;
                                                }
                                                phi_35739_ = _e7046_;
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
                                                            phi_34815_ = true;
                                                            break;
                                                        }
                                                        let _e6999_ = scan_scratch[_e6996_];
                                                        let _e7000_ = (_e6990_.member_1_ < 4u);
                                                        if _e7000_ {
                                                        } else {
                                                            phi_34815_ = true;
                                                            break;
                                                        }
                                                        local_19_[_e6990_.member_1_] = _e6999_;
                                                        let _e7004_ = (((4u + _e6990_.member_1_) * 128u) + _e6973_);
                                                        if (_e7004_ < 1536u) {
                                                        } else {
                                                            phi_34815_ = true;
                                                            break;
                                                        }
                                                        let _e7007_ = scan_scratch[_e7004_];
                                                        if _e7000_ {
                                                        } else {
                                                            phi_34815_ = true;
                                                            break;
                                                        }
                                                        local_20_[_e6990_.member_1_] = _e7007_;
                                                    }
                                                    phi_18714_ = _e6988_;
                                                    phi_34815_ = _e6955_;
                                                    if !(_e6994_) {
                                                        break;
                                                    }
                                                }
                                                let _e7011_ = phi_34815_;
                                                phi_35748_ = _e7011_;
                                                if _e7011_ {
                                                    break;
                                                }
                                                phi_35739_ = _e7011_;
                                            }
                                            let _e7048_ = phi_35739_;
                                            let _e7049_ = local_19_;
                                            let _e7067_ = select(0f, _e862_, (bitcast<f32>((bitcast<u32>(_e862_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e7069_ = select(0f, _e880_, (bitcast<f32>((bitcast<u32>(_e880_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e7071_ = select(0f, _e898_, (bitcast<f32>((bitcast<u32>(_e898_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e7073_ = select(0f, _e916_, (bitcast<f32>((bitcast<u32>(_e916_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e7074_ = (_e7067_ != _e7067_);
                                            if _e7074_ {
                                                phi_28466_ = true;
                                            } else {
                                                phi_28466_ = (0f >= _e7067_);
                                            }
                                            let _e7077_ = phi_28466_;
                                            let _e7078_ = select(_e7067_, 0f, _e7077_);
                                            let _e7079_ = (_e7069_ != _e7069_);
                                            if _e7079_ {
                                                phi_28481_ = true;
                                            } else {
                                                phi_28481_ = (0f >= _e7069_);
                                            }
                                            let _e7082_ = phi_28481_;
                                            let _e7083_ = select(_e7069_, 0f, _e7082_);
                                            let _e7084_ = (_e7071_ != _e7071_);
                                            if _e7084_ {
                                                phi_28496_ = true;
                                            } else {
                                                phi_28496_ = (0f >= _e7071_);
                                            }
                                            let _e7087_ = phi_28496_;
                                            let _e7088_ = select(_e7071_, 0f, _e7087_);
                                            let _e7089_ = (_e7073_ != _e7073_);
                                            if _e7089_ {
                                                phi_28511_ = true;
                                            } else {
                                                phi_28511_ = (0f >= _e7073_);
                                            }
                                            let _e7092_ = phi_28511_;
                                            let _e7093_ = select(_e7073_, 0f, _e7092_);
                                            if (_e7078_ != _e7078_) {
                                                phi_28526_ = true;
                                            } else {
                                                phi_28526_ = (1f <= _e7078_);
                                            }
                                            let _e7097_ = phi_28526_;
                                            let _e7098_ = select(_e7078_, 1f, _e7097_);
                                            if (_e7083_ != _e7083_) {
                                                phi_28541_ = true;
                                            } else {
                                                phi_28541_ = (1f <= _e7083_);
                                            }
                                            let _e7102_ = phi_28541_;
                                            let _e7103_ = select(_e7083_, 1f, _e7102_);
                                            if (_e7088_ != _e7088_) {
                                                phi_28556_ = true;
                                            } else {
                                                phi_28556_ = (1f <= _e7088_);
                                            }
                                            let _e7107_ = phi_28556_;
                                            let _e7108_ = select(_e7088_, 1f, _e7107_);
                                            if (_e7093_ != _e7093_) {
                                                phi_28571_ = true;
                                            } else {
                                                phi_28571_ = (1f <= _e7093_);
                                            }
                                            let _e7112_ = phi_28571_;
                                            let _e7113_ = select(_e7093_, 1f, _e7112_);
                                            let _e7127_ = select(0f, _e7049_[0], (bitcast<f32>((bitcast<u32>(_e7049_[0]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e7129_ = select(0f, _e7049_[1], (bitcast<f32>((bitcast<u32>(_e7049_[1]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e7131_ = select(0f, _e7049_[2], (bitcast<f32>((bitcast<u32>(_e7049_[2]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e7133_ = select(0f, _e7049_[3], (bitcast<f32>((bitcast<u32>(_e7049_[3]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e7134_ = (_e7127_ != _e7127_);
                                            if _e7134_ {
                                                phi_28586_ = true;
                                            } else {
                                                phi_28586_ = (-4096f >= _e7127_);
                                            }
                                            let _e7137_ = phi_28586_;
                                            let _e7138_ = select(_e7127_, -4096f, _e7137_);
                                            let _e7139_ = (_e7129_ != _e7129_);
                                            if _e7139_ {
                                                phi_28601_ = true;
                                            } else {
                                                phi_28601_ = (-4096f >= _e7129_);
                                            }
                                            let _e7142_ = phi_28601_;
                                            let _e7143_ = select(_e7129_, -4096f, _e7142_);
                                            let _e7144_ = (_e7131_ != _e7131_);
                                            if _e7144_ {
                                                phi_28616_ = true;
                                            } else {
                                                phi_28616_ = (-4096f >= _e7131_);
                                            }
                                            let _e7147_ = phi_28616_;
                                            let _e7148_ = select(_e7131_, -4096f, _e7147_);
                                            let _e7149_ = (_e7133_ != _e7133_);
                                            if _e7149_ {
                                                phi_28631_ = true;
                                            } else {
                                                phi_28631_ = (-4096f >= _e7133_);
                                            }
                                            let _e7152_ = phi_28631_;
                                            let _e7153_ = select(_e7133_, -4096f, _e7152_);
                                            if (_e7138_ != _e7138_) {
                                                phi_28646_ = true;
                                            } else {
                                                phi_28646_ = (4096f <= _e7138_);
                                            }
                                            let _e7157_ = phi_28646_;
                                            let _e7158_ = select(_e7138_, 4096f, _e7157_);
                                            if (_e7143_ != _e7143_) {
                                                phi_28661_ = true;
                                            } else {
                                                phi_28661_ = (4096f <= _e7143_);
                                            }
                                            let _e7162_ = phi_28661_;
                                            let _e7163_ = select(_e7143_, 4096f, _e7162_);
                                            if (_e7148_ != _e7148_) {
                                                phi_28676_ = true;
                                            } else {
                                                phi_28676_ = (4096f <= _e7148_);
                                            }
                                            let _e7167_ = phi_28676_;
                                            let _e7168_ = select(_e7148_, 4096f, _e7167_);
                                            if (_e7153_ != _e7153_) {
                                                phi_28691_ = true;
                                            } else {
                                                phi_28691_ = (4096f <= _e7153_);
                                            }
                                            let _e7172_ = phi_28691_;
                                            let _e7173_ = select(_e7153_, 4096f, _e7172_);
                                            let _e7195_ = select(0f, _e6959_.member[0], (bitcast<f32>((bitcast<u32>(_e6959_.member[0]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e7197_ = select(0f, _e6959_.member[1], (bitcast<f32>((bitcast<u32>(_e6959_.member[1]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e7199_ = select(0f, _e6959_.member[2], (bitcast<f32>((bitcast<u32>(_e6959_.member[2]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e7201_ = select(0f, _e6959_.member[3], (bitcast<f32>((bitcast<u32>(_e6959_.member[3]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            if (_e7195_ != _e7195_) {
                                                phi_28706_ = true;
                                            } else {
                                                phi_28706_ = (-4096f >= _e7195_);
                                            }
                                            let _e7205_ = phi_28706_;
                                            let _e7206_ = select(_e7195_, -4096f, _e7205_);
                                            if (_e7197_ != _e7197_) {
                                                phi_28721_ = true;
                                            } else {
                                                phi_28721_ = (-4096f >= _e7197_);
                                            }
                                            let _e7210_ = phi_28721_;
                                            let _e7211_ = select(_e7197_, -4096f, _e7210_);
                                            if (_e7199_ != _e7199_) {
                                                phi_28736_ = true;
                                            } else {
                                                phi_28736_ = (-4096f >= _e7199_);
                                            }
                                            let _e7215_ = phi_28736_;
                                            let _e7216_ = select(_e7199_, -4096f, _e7215_);
                                            if (_e7201_ != _e7201_) {
                                                phi_28751_ = true;
                                            } else {
                                                phi_28751_ = (-4096f >= _e7201_);
                                            }
                                            let _e7220_ = phi_28751_;
                                            let _e7221_ = select(_e7201_, -4096f, _e7220_);
                                            if (_e7206_ != _e7206_) {
                                                phi_28766_ = true;
                                            } else {
                                                phi_28766_ = (4096f <= _e7206_);
                                            }
                                            let _e7225_ = phi_28766_;
                                            let _e7226_ = select(_e7206_, 4096f, _e7225_);
                                            if (_e7211_ != _e7211_) {
                                                phi_28781_ = true;
                                            } else {
                                                phi_28781_ = (4096f <= _e7211_);
                                            }
                                            let _e7230_ = phi_28781_;
                                            let _e7231_ = select(_e7211_, 4096f, _e7230_);
                                            if (_e7216_ != _e7216_) {
                                                phi_28796_ = true;
                                            } else {
                                                phi_28796_ = (4096f <= _e7216_);
                                            }
                                            let _e7235_ = phi_28796_;
                                            let _e7236_ = select(_e7216_, 4096f, _e7235_);
                                            if (_e7221_ != _e7221_) {
                                                phi_28811_ = true;
                                            } else {
                                                phi_28811_ = (4096f <= _e7221_);
                                            }
                                            let _e7240_ = phi_28811_;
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
                                                phi_28826_ = true;
                                            } else {
                                                phi_28826_ = (0.000000000001f >= _e7251_);
                                            }
                                            let _e7262_ = phi_28826_;
                                            let _e7263_ = select(_e7251_, 0.000000000001f, _e7262_);
                                            if (_e7252_ != _e7252_) {
                                                phi_28841_ = true;
                                            } else {
                                                phi_28841_ = (0.000000000001f >= _e7252_);
                                            }
                                            let _e7267_ = phi_28841_;
                                            let _e7268_ = select(_e7252_, 0.000000000001f, _e7267_);
                                            if (_e7253_ != _e7253_) {
                                                phi_28856_ = true;
                                            } else {
                                                phi_28856_ = (0.000000000001f >= _e7253_);
                                            }
                                            let _e7272_ = phi_28856_;
                                            let _e7273_ = select(_e7253_, 0.000000000001f, _e7272_);
                                            if (_e7254_ != _e7254_) {
                                                phi_28871_ = true;
                                            } else {
                                                phi_28871_ = (0.000000000001f >= _e7254_);
                                            }
                                            let _e7277_ = phi_28871_;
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
                                                phi_28886_ = true;
                                            } else {
                                                phi_28886_ = (0.000000000001f >= _e7255_);
                                            }
                                            let _e7354_ = phi_28886_;
                                            let _e7355_ = select(_e7255_, 0.000000000001f, _e7354_);
                                            if (_e7256_ != _e7256_) {
                                                phi_28901_ = true;
                                            } else {
                                                phi_28901_ = (0.000000000001f >= _e7256_);
                                            }
                                            let _e7359_ = phi_28901_;
                                            let _e7360_ = select(_e7256_, 0.000000000001f, _e7359_);
                                            if (_e7257_ != _e7257_) {
                                                phi_28916_ = true;
                                            } else {
                                                phi_28916_ = (0.000000000001f >= _e7257_);
                                            }
                                            let _e7364_ = phi_28916_;
                                            let _e7365_ = select(_e7257_, 0.000000000001f, _e7364_);
                                            if (_e7258_ != _e7258_) {
                                                phi_28931_ = true;
                                            } else {
                                                phi_28931_ = (0.000000000001f >= _e7258_);
                                            }
                                            let _e7369_ = phi_28931_;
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
                                                phi_28946_ = true;
                                            } else {
                                                phi_28946_ = (_e7737_ >= _e7725_);
                                            }
                                            let _e7750_ = phi_28946_;
                                            if (_e7728_ != _e7728_) {
                                                phi_28961_ = true;
                                            } else {
                                                phi_28961_ = (_e7740_ >= _e7728_);
                                            }
                                            let _e7755_ = phi_28961_;
                                            if (_e7731_ != _e7731_) {
                                                phi_28976_ = true;
                                            } else {
                                                phi_28976_ = (_e7743_ >= _e7731_);
                                            }
                                            let _e7760_ = phi_28976_;
                                            if (_e7734_ != _e7734_) {
                                                phi_28991_ = true;
                                            } else {
                                                phi_28991_ = (_e7746_ >= _e7734_);
                                            }
                                            let _e7765_ = phi_28991_;
                                            if (_e7671_ != _e7671_) {
                                                phi_29006_ = true;
                                            } else {
                                                phi_29006_ = (-1f >= _e7671_);
                                            }
                                            let _e7770_ = phi_29006_;
                                            let _e7771_ = select(_e7671_, -1f, _e7770_);
                                            if (_e7672_ != _e7672_) {
                                                phi_29021_ = true;
                                            } else {
                                                phi_29021_ = (-1f >= _e7672_);
                                            }
                                            let _e7775_ = phi_29021_;
                                            let _e7776_ = select(_e7672_, -1f, _e7775_);
                                            if (_e7673_ != _e7673_) {
                                                phi_29036_ = true;
                                            } else {
                                                phi_29036_ = (-1f >= _e7673_);
                                            }
                                            let _e7780_ = phi_29036_;
                                            let _e7781_ = select(_e7673_, -1f, _e7780_);
                                            if (_e7674_ != _e7674_) {
                                                phi_29051_ = true;
                                            } else {
                                                phi_29051_ = (-1f >= _e7674_);
                                            }
                                            let _e7785_ = phi_29051_;
                                            let _e7786_ = select(_e7674_, -1f, _e7785_);
                                            if (_e7771_ != _e7771_) {
                                                phi_29066_ = true;
                                            } else {
                                                phi_29066_ = (1f <= _e7771_);
                                            }
                                            let _e7790_ = phi_29066_;
                                            if (_e7776_ != _e7776_) {
                                                phi_29081_ = true;
                                            } else {
                                                phi_29081_ = (1f <= _e7776_);
                                            }
                                            let _e7795_ = phi_29081_;
                                            if (_e7781_ != _e7781_) {
                                                phi_29096_ = true;
                                            } else {
                                                phi_29096_ = (1f <= _e7781_);
                                            }
                                            let _e7800_ = phi_29096_;
                                            if (_e7786_ != _e7786_) {
                                                phi_29111_ = true;
                                            } else {
                                                phi_29111_ = (1f <= _e7786_);
                                            }
                                            let _e7805_ = phi_29111_;
                                            let _e7807_ = (select(_e7725_, _e7737_, _e7750_) <= 0f);
                                            let _e7808_ = select(select(_e7771_, 1f, _e7790_), 0f, _e7807_);
                                            let _e7809_ = (select(_e7728_, _e7740_, _e7755_) <= 0f);
                                            let _e7810_ = select(select(_e7776_, 1f, _e7795_), 0f, _e7809_);
                                            let _e7811_ = (select(_e7731_, _e7743_, _e7760_) <= 0f);
                                            let _e7812_ = select(select(_e7781_, 1f, _e7800_), 0f, _e7811_);
                                            let _e7813_ = (select(_e7734_, _e7746_, _e7765_) <= 0f);
                                            let _e7814_ = select(select(_e7786_, 1f, _e7805_), 0f, _e7813_);
                                            if (_e7719_ != _e7719_) {
                                                phi_29126_ = true;
                                            } else {
                                                phi_29126_ = (0f >= _e7719_);
                                            }
                                            let _e7819_ = phi_29126_;
                                            let _e7820_ = select(_e7719_, 0f, _e7819_);
                                            if (_e7720_ != _e7720_) {
                                                phi_29141_ = true;
                                            } else {
                                                phi_29141_ = (0f >= _e7720_);
                                            }
                                            let _e7824_ = phi_29141_;
                                            let _e7825_ = select(_e7720_, 0f, _e7824_);
                                            if (_e7721_ != _e7721_) {
                                                phi_29156_ = true;
                                            } else {
                                                phi_29156_ = (0f >= _e7721_);
                                            }
                                            let _e7829_ = phi_29156_;
                                            let _e7830_ = select(_e7721_, 0f, _e7829_);
                                            if (_e7722_ != _e7722_) {
                                                phi_29171_ = true;
                                            } else {
                                                phi_29171_ = (0f >= _e7722_);
                                            }
                                            let _e7834_ = phi_29171_;
                                            let _e7835_ = select(_e7722_, 0f, _e7834_);
                                            if (_e7820_ != _e7820_) {
                                                phi_29186_ = true;
                                            } else {
                                                phi_29186_ = (1f <= _e7820_);
                                            }
                                            let _e7839_ = phi_29186_;
                                            if (_e7825_ != _e7825_) {
                                                phi_29201_ = true;
                                            } else {
                                                phi_29201_ = (1f <= _e7825_);
                                            }
                                            let _e7844_ = phi_29201_;
                                            if (_e7830_ != _e7830_) {
                                                phi_29216_ = true;
                                            } else {
                                                phi_29216_ = (1f <= _e7830_);
                                            }
                                            let _e7849_ = phi_29216_;
                                            if (_e7835_ != _e7835_) {
                                                phi_29231_ = true;
                                            } else {
                                                phi_29231_ = (1f <= _e7835_);
                                            }
                                            let _e7854_ = phi_29231_;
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
                                                phi_20211_ = type_33_(type_32_(array<f32, 4>(_e7808_, _e7810_, _e7812_, _e7814_)), type_32_(_e7860_), type_32_(_e7242_));
                                            } else {
                                                if _e7134_ {
                                                    phi_29246_ = true;
                                                } else {
                                                    phi_29246_ = (-4096f >= _e7127_);
                                                }
                                                let _e7879_ = phi_29246_;
                                                let _e7880_ = select(_e7127_, -4096f, _e7879_);
                                                if _e7139_ {
                                                    phi_29261_ = true;
                                                } else {
                                                    phi_29261_ = (-4096f >= _e7129_);
                                                }
                                                let _e7883_ = phi_29261_;
                                                let _e7884_ = select(_e7129_, -4096f, _e7883_);
                                                if _e7144_ {
                                                    phi_29276_ = true;
                                                } else {
                                                    phi_29276_ = (-4096f >= _e7131_);
                                                }
                                                let _e7887_ = phi_29276_;
                                                let _e7888_ = select(_e7131_, -4096f, _e7887_);
                                                if _e7149_ {
                                                    phi_29291_ = true;
                                                } else {
                                                    phi_29291_ = (-4096f >= _e7133_);
                                                }
                                                let _e7891_ = phi_29291_;
                                                let _e7892_ = select(_e7133_, -4096f, _e7891_);
                                                if (_e7880_ != _e7880_) {
                                                    phi_29306_ = true;
                                                } else {
                                                    phi_29306_ = (4096f <= _e7880_);
                                                }
                                                let _e7896_ = phi_29306_;
                                                let _e7897_ = select(_e7880_, 4096f, _e7896_);
                                                if (_e7884_ != _e7884_) {
                                                    phi_29321_ = true;
                                                } else {
                                                    phi_29321_ = (4096f <= _e7884_);
                                                }
                                                let _e7901_ = phi_29321_;
                                                let _e7902_ = select(_e7884_, 4096f, _e7901_);
                                                if (_e7888_ != _e7888_) {
                                                    phi_29336_ = true;
                                                } else {
                                                    phi_29336_ = (4096f <= _e7888_);
                                                }
                                                let _e7906_ = phi_29336_;
                                                let _e7907_ = select(_e7888_, 4096f, _e7906_);
                                                if (_e7892_ != _e7892_) {
                                                    phi_29351_ = true;
                                                } else {
                                                    phi_29351_ = (4096f <= _e7892_);
                                                }
                                                let _e7911_ = phi_29351_;
                                                let _e7912_ = select(_e7892_, 4096f, _e7911_);
                                                let _e7926_ = select(0f, _e7897_, (bitcast<f32>((bitcast<u32>(_e7897_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                let _e7928_ = select(0f, _e7902_, (bitcast<f32>((bitcast<u32>(_e7902_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                let _e7930_ = select(0f, _e7907_, (bitcast<f32>((bitcast<u32>(_e7907_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                let _e7932_ = select(0f, _e7912_, (bitcast<f32>((bitcast<u32>(_e7912_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                if (_e7926_ != _e7926_) {
                                                    phi_29366_ = true;
                                                } else {
                                                    phi_29366_ = (-1000000000000000000f >= _e7926_);
                                                }
                                                let _e7936_ = phi_29366_;
                                                let _e7937_ = select(_e7926_, -1000000000000000000f, _e7936_);
                                                if (_e7928_ != _e7928_) {
                                                    phi_29381_ = true;
                                                } else {
                                                    phi_29381_ = (-1000000000000000000f >= _e7928_);
                                                }
                                                let _e7941_ = phi_29381_;
                                                let _e7942_ = select(_e7928_, -1000000000000000000f, _e7941_);
                                                if (_e7930_ != _e7930_) {
                                                    phi_29396_ = true;
                                                } else {
                                                    phi_29396_ = (-1000000000000000000f >= _e7930_);
                                                }
                                                let _e7946_ = phi_29396_;
                                                let _e7947_ = select(_e7930_, -1000000000000000000f, _e7946_);
                                                if (_e7932_ != _e7932_) {
                                                    phi_29411_ = true;
                                                } else {
                                                    phi_29411_ = (-1000000000000000000f >= _e7932_);
                                                }
                                                let _e7951_ = phi_29411_;
                                                let _e7952_ = select(_e7932_, -1000000000000000000f, _e7951_);
                                                if (_e7937_ != _e7937_) {
                                                    phi_29426_ = true;
                                                } else {
                                                    phi_29426_ = (1000000000000000000f <= _e7937_);
                                                }
                                                let _e7956_ = phi_29426_;
                                                let _e7957_ = select(_e7937_, 1000000000000000000f, _e7956_);
                                                if (_e7942_ != _e7942_) {
                                                    phi_29441_ = true;
                                                } else {
                                                    phi_29441_ = (1000000000000000000f <= _e7942_);
                                                }
                                                let _e7961_ = phi_29441_;
                                                let _e7962_ = select(_e7942_, 1000000000000000000f, _e7961_);
                                                if (_e7947_ != _e7947_) {
                                                    phi_29456_ = true;
                                                } else {
                                                    phi_29456_ = (1000000000000000000f <= _e7947_);
                                                }
                                                let _e7966_ = phi_29456_;
                                                let _e7967_ = select(_e7947_, 1000000000000000000f, _e7966_);
                                                if (_e7952_ != _e7952_) {
                                                    phi_29471_ = true;
                                                } else {
                                                    phi_29471_ = (1000000000000000000f <= _e7952_);
                                                }
                                                let _e7971_ = phi_29471_;
                                                let _e7972_ = select(_e7952_, 1000000000000000000f, _e7971_);
                                                let _e7986_ = select(_e7957_, 0f, (bitcast<f32>((bitcast<u32>(_e7957_) & 2147483647u)) <= 0f));
                                                let _e7988_ = select(_e7962_, 0f, (bitcast<f32>((bitcast<u32>(_e7962_) & 2147483647u)) <= 0f));
                                                let _e7990_ = select(_e7967_, 0f, (bitcast<f32>((bitcast<u32>(_e7967_) & 2147483647u)) <= 0f));
                                                let _e7992_ = select(_e7972_, 0f, (bitcast<f32>((bitcast<u32>(_e7972_) & 2147483647u)) <= 0f));
                                                let _e7994_ = select(0f, _e7226_, (_e7737_ <= 340282350000000000000000000000000000000f));
                                                let _e7996_ = select(0f, _e7231_, (_e7740_ <= 340282350000000000000000000000000000000f));
                                                let _e7998_ = select(0f, _e7236_, (_e7743_ <= 340282350000000000000000000000000000000f));
                                                let _e8000_ = select(0f, _e7241_, (_e7746_ <= 340282350000000000000000000000000000000f));
                                                if (_e7994_ != _e7994_) {
                                                    phi_29486_ = true;
                                                } else {
                                                    phi_29486_ = (-1000000000000000000f >= _e7994_);
                                                }
                                                let _e8004_ = phi_29486_;
                                                let _e8005_ = select(_e7994_, -1000000000000000000f, _e8004_);
                                                if (_e7996_ != _e7996_) {
                                                    phi_29501_ = true;
                                                } else {
                                                    phi_29501_ = (-1000000000000000000f >= _e7996_);
                                                }
                                                let _e8009_ = phi_29501_;
                                                let _e8010_ = select(_e7996_, -1000000000000000000f, _e8009_);
                                                if (_e7998_ != _e7998_) {
                                                    phi_29516_ = true;
                                                } else {
                                                    phi_29516_ = (-1000000000000000000f >= _e7998_);
                                                }
                                                let _e8014_ = phi_29516_;
                                                let _e8015_ = select(_e7998_, -1000000000000000000f, _e8014_);
                                                if (_e8000_ != _e8000_) {
                                                    phi_29531_ = true;
                                                } else {
                                                    phi_29531_ = (-1000000000000000000f >= _e8000_);
                                                }
                                                let _e8019_ = phi_29531_;
                                                let _e8020_ = select(_e8000_, -1000000000000000000f, _e8019_);
                                                if (_e8005_ != _e8005_) {
                                                    phi_29546_ = true;
                                                } else {
                                                    phi_29546_ = (1000000000000000000f <= _e8005_);
                                                }
                                                let _e8024_ = phi_29546_;
                                                let _e8025_ = select(_e8005_, 1000000000000000000f, _e8024_);
                                                if (_e8010_ != _e8010_) {
                                                    phi_29561_ = true;
                                                } else {
                                                    phi_29561_ = (1000000000000000000f <= _e8010_);
                                                }
                                                let _e8029_ = phi_29561_;
                                                let _e8030_ = select(_e8010_, 1000000000000000000f, _e8029_);
                                                if (_e8015_ != _e8015_) {
                                                    phi_29576_ = true;
                                                } else {
                                                    phi_29576_ = (1000000000000000000f <= _e8015_);
                                                }
                                                let _e8034_ = phi_29576_;
                                                let _e8035_ = select(_e8015_, 1000000000000000000f, _e8034_);
                                                if (_e8020_ != _e8020_) {
                                                    phi_29591_ = true;
                                                } else {
                                                    phi_29591_ = (1000000000000000000f <= _e8020_);
                                                }
                                                let _e8039_ = phi_29591_;
                                                let _e8040_ = select(_e8020_, 1000000000000000000f, _e8039_);
                                                let _e8054_ = select(_e8025_, 0f, (bitcast<f32>((bitcast<u32>(_e8025_) & 2147483647u)) <= 0f));
                                                let _e8056_ = select(_e8030_, 0f, (bitcast<f32>((bitcast<u32>(_e8030_) & 2147483647u)) <= 0f));
                                                let _e8058_ = select(_e8035_, 0f, (bitcast<f32>((bitcast<u32>(_e8035_) & 2147483647u)) <= 0f));
                                                let _e8060_ = select(_e8040_, 0f, (bitcast<f32>((bitcast<u32>(_e8040_) & 2147483647u)) <= 0f));
                                                let _e8061_ = (_e7986_ != _e7986_);
                                                if _e8061_ {
                                                    phi_29606_ = true;
                                                } else {
                                                    phi_29606_ = (_e8054_ <= _e7986_);
                                                }
                                                let _e8064_ = phi_29606_;
                                                let _e8065_ = select(_e7986_, _e8054_, _e8064_);
                                                let _e8066_ = (_e7988_ != _e7988_);
                                                if _e8066_ {
                                                    phi_29621_ = true;
                                                } else {
                                                    phi_29621_ = (_e8056_ <= _e7988_);
                                                }
                                                let _e8069_ = phi_29621_;
                                                let _e8070_ = select(_e7988_, _e8056_, _e8069_);
                                                let _e8071_ = (_e7990_ != _e7990_);
                                                if _e8071_ {
                                                    phi_29636_ = true;
                                                } else {
                                                    phi_29636_ = (_e8058_ <= _e7990_);
                                                }
                                                let _e8074_ = phi_29636_;
                                                let _e8075_ = select(_e7990_, _e8058_, _e8074_);
                                                let _e8076_ = (_e7992_ != _e7992_);
                                                if _e8076_ {
                                                    phi_29651_ = true;
                                                } else {
                                                    phi_29651_ = (_e8060_ <= _e7992_);
                                                }
                                                let _e8079_ = phi_29651_;
                                                let _e8080_ = select(_e7992_, _e8060_, _e8079_);
                                                if _e8061_ {
                                                    phi_29666_ = true;
                                                } else {
                                                    phi_29666_ = (_e8054_ >= _e7986_);
                                                }
                                                let _e8083_ = phi_29666_;
                                                let _e8084_ = select(_e7986_, _e8054_, _e8083_);
                                                if _e8066_ {
                                                    phi_29681_ = true;
                                                } else {
                                                    phi_29681_ = (_e8056_ >= _e7988_);
                                                }
                                                let _e8087_ = phi_29681_;
                                                let _e8088_ = select(_e7988_, _e8056_, _e8087_);
                                                if _e8071_ {
                                                    phi_29696_ = true;
                                                } else {
                                                    phi_29696_ = (_e8058_ >= _e7990_);
                                                }
                                                let _e8091_ = phi_29696_;
                                                let _e8092_ = select(_e7990_, _e8058_, _e8091_);
                                                if _e8076_ {
                                                    phi_29711_ = true;
                                                } else {
                                                    phi_29711_ = (_e8060_ >= _e7992_);
                                                }
                                                let _e8095_ = phi_29711_;
                                                let _e8096_ = select(_e7992_, _e8060_, _e8095_);
                                                if (_e8065_ != _e8065_) {
                                                    phi_29726_ = true;
                                                } else {
                                                    phi_29726_ = (-1f >= _e8065_);
                                                }
                                                let _e8100_ = phi_29726_;
                                                let _e8101_ = select(_e8065_, -1f, _e8100_);
                                                if (_e8070_ != _e8070_) {
                                                    phi_29741_ = true;
                                                } else {
                                                    phi_29741_ = (-1f >= _e8070_);
                                                }
                                                let _e8105_ = phi_29741_;
                                                let _e8106_ = select(_e8070_, -1f, _e8105_);
                                                if (_e8075_ != _e8075_) {
                                                    phi_29756_ = true;
                                                } else {
                                                    phi_29756_ = (-1f >= _e8075_);
                                                }
                                                let _e8110_ = phi_29756_;
                                                let _e8111_ = select(_e8075_, -1f, _e8110_);
                                                if (_e8080_ != _e8080_) {
                                                    phi_29771_ = true;
                                                } else {
                                                    phi_29771_ = (-1f >= _e8080_);
                                                }
                                                let _e8115_ = phi_29771_;
                                                let _e8116_ = select(_e8080_, -1f, _e8115_);
                                                if (_e8101_ != _e8101_) {
                                                    phi_29786_ = true;
                                                } else {
                                                    phi_29786_ = (1f <= _e8101_);
                                                }
                                                let _e8120_ = phi_29786_;
                                                let _e8121_ = select(_e8101_, 1f, _e8120_);
                                                if (_e8106_ != _e8106_) {
                                                    phi_29801_ = true;
                                                } else {
                                                    phi_29801_ = (1f <= _e8106_);
                                                }
                                                let _e8125_ = phi_29801_;
                                                let _e8126_ = select(_e8106_, 1f, _e8125_);
                                                if (_e8111_ != _e8111_) {
                                                    phi_29816_ = true;
                                                } else {
                                                    phi_29816_ = (1f <= _e8111_);
                                                }
                                                let _e8130_ = phi_29816_;
                                                let _e8131_ = select(_e8111_, 1f, _e8130_);
                                                if (_e8116_ != _e8116_) {
                                                    phi_29831_ = true;
                                                } else {
                                                    phi_29831_ = (1f <= _e8116_);
                                                }
                                                let _e8135_ = phi_29831_;
                                                let _e8136_ = select(_e8116_, 1f, _e8135_);
                                                if (_e8084_ != _e8084_) {
                                                    phi_29846_ = true;
                                                } else {
                                                    phi_29846_ = (-1f >= _e8084_);
                                                }
                                                let _e8140_ = phi_29846_;
                                                let _e8141_ = select(_e8084_, -1f, _e8140_);
                                                if (_e8088_ != _e8088_) {
                                                    phi_29861_ = true;
                                                } else {
                                                    phi_29861_ = (-1f >= _e8088_);
                                                }
                                                let _e8145_ = phi_29861_;
                                                let _e8146_ = select(_e8088_, -1f, _e8145_);
                                                if (_e8092_ != _e8092_) {
                                                    phi_29876_ = true;
                                                } else {
                                                    phi_29876_ = (-1f >= _e8092_);
                                                }
                                                let _e8150_ = phi_29876_;
                                                let _e8151_ = select(_e8092_, -1f, _e8150_);
                                                if (_e8096_ != _e8096_) {
                                                    phi_29891_ = true;
                                                } else {
                                                    phi_29891_ = (-1f >= _e8096_);
                                                }
                                                let _e8155_ = phi_29891_;
                                                let _e8156_ = select(_e8096_, -1f, _e8155_);
                                                if (_e8141_ != _e8141_) {
                                                    phi_29906_ = true;
                                                } else {
                                                    phi_29906_ = (1f <= _e8141_);
                                                }
                                                let _e8160_ = phi_29906_;
                                                let _e8161_ = select(_e8141_, 1f, _e8160_);
                                                if (_e8146_ != _e8146_) {
                                                    phi_29921_ = true;
                                                } else {
                                                    phi_29921_ = (1f <= _e8146_);
                                                }
                                                let _e8165_ = phi_29921_;
                                                let _e8166_ = select(_e8146_, 1f, _e8165_);
                                                if (_e8151_ != _e8151_) {
                                                    phi_29936_ = true;
                                                } else {
                                                    phi_29936_ = (1f <= _e8151_);
                                                }
                                                let _e8170_ = phi_29936_;
                                                let _e8171_ = select(_e8151_, 1f, _e8170_);
                                                if (_e8156_ != _e8156_) {
                                                    phi_29951_ = true;
                                                } else {
                                                    phi_29951_ = (1f <= _e8156_);
                                                }
                                                let _e8175_ = phi_29951_;
                                                let _e8176_ = select(_e8156_, 1f, _e8175_);
                                                let _e8181_ = (0.5f * (_e8161_ + _e8121_));
                                                let _e8182_ = (0.5f * (_e8166_ + _e8126_));
                                                let _e8183_ = (0.5f * (_e8171_ + _e8131_));
                                                let _e8184_ = (0.5f * (_e8176_ + _e8136_));
                                                let _e8185_ = (_e8161_ - _e8121_);
                                                let _e8186_ = (_e8166_ - _e8126_);
                                                let _e8187_ = (_e8171_ - _e8131_);
                                                let _e8188_ = (_e8176_ - _e8136_);
                                                let _e8189_ = (0.5f * _e8185_);
                                                let _e8190_ = (0.5f * _e8186_);
                                                let _e8191_ = (0.5f * _e8187_);
                                                let _e8192_ = (0.5f * _e8188_);
                                                let _e8193_ = (_e8181_ * _e8181_);
                                                let _e8194_ = (_e8182_ * _e8182_);
                                                let _e8195_ = (_e8183_ * _e8183_);
                                                let _e8196_ = (_e8184_ * _e8184_);
                                                let _e8197_ = (_e8189_ * _e8189_);
                                                let _e8198_ = (_e8190_ * _e8190_);
                                                let _e8199_ = (_e8191_ * _e8191_);
                                                let _e8200_ = (_e8192_ * _e8192_);
                                                if (_e8185_ != _e8185_) {
                                                    phi_29966_ = true;
                                                } else {
                                                    phi_29966_ = (0f >= _e8185_);
                                                }
                                                let _e8204_ = phi_29966_;
                                                if (_e8186_ != _e8186_) {
                                                    phi_29981_ = true;
                                                } else {
                                                    phi_29981_ = (0f >= _e8186_);
                                                }
                                                let _e8209_ = phi_29981_;
                                                if (_e8187_ != _e8187_) {
                                                    phi_29996_ = true;
                                                } else {
                                                    phi_29996_ = (0f >= _e8187_);
                                                }
                                                let _e8214_ = phi_29996_;
                                                if (_e8188_ != _e8188_) {
                                                    phi_30011_ = true;
                                                } else {
                                                    phi_30011_ = (0f >= _e8188_);
                                                }
                                                let _e8219_ = phi_30011_;
                                                let _e8221_ = (_e8084_ - _e8065_);
                                                let _e8222_ = (_e8088_ - _e8070_);
                                                let _e8223_ = (_e8092_ - _e8075_);
                                                let _e8224_ = (_e8096_ - _e8080_);
                                                let _e8227_ = bitcast<f32>((bitcast<u32>(_e7986_) & 2147483647u));
                                                let _e8230_ = bitcast<f32>((bitcast<u32>(_e7988_) & 2147483647u));
                                                let _e8233_ = bitcast<f32>((bitcast<u32>(_e7990_) & 2147483647u));
                                                let _e8236_ = bitcast<f32>((bitcast<u32>(_e7992_) & 2147483647u));
                                                let _e8239_ = bitcast<f32>((bitcast<u32>(_e8054_) & 2147483647u));
                                                let _e8242_ = bitcast<f32>((bitcast<u32>(_e8056_) & 2147483647u));
                                                let _e8245_ = bitcast<f32>((bitcast<u32>(_e8058_) & 2147483647u));
                                                let _e8248_ = bitcast<f32>((bitcast<u32>(_e8060_) & 2147483647u));
                                                if (_e8227_ != _e8227_) {
                                                    phi_30026_ = true;
                                                } else {
                                                    phi_30026_ = (_e8239_ >= _e8227_);
                                                }
                                                let _e8252_ = phi_30026_;
                                                let _e8253_ = select(_e8227_, _e8239_, _e8252_);
                                                if (_e8230_ != _e8230_) {
                                                    phi_30041_ = true;
                                                } else {
                                                    phi_30041_ = (_e8242_ >= _e8230_);
                                                }
                                                let _e8257_ = phi_30041_;
                                                let _e8258_ = select(_e8230_, _e8242_, _e8257_);
                                                if (_e8233_ != _e8233_) {
                                                    phi_30056_ = true;
                                                } else {
                                                    phi_30056_ = (_e8245_ >= _e8233_);
                                                }
                                                let _e8262_ = phi_30056_;
                                                let _e8263_ = select(_e8233_, _e8245_, _e8262_);
                                                if (_e8236_ != _e8236_) {
                                                    phi_30071_ = true;
                                                } else {
                                                    phi_30071_ = (_e8248_ >= _e8236_);
                                                }
                                                let _e8267_ = phi_30071_;
                                                let _e8268_ = select(_e8236_, _e8248_, _e8267_);
                                                let _e8273_ = (1f - (_e8193_ + _e8197_));
                                                let _e8274_ = (1f - (_e8194_ + _e8198_));
                                                let _e8275_ = (1f - (_e8195_ + _e8199_));
                                                let _e8276_ = (1f - (_e8196_ + _e8200_));
                                                let _e8302_ = select(((_e8181_ * _e8273_) * ((_e8273_ * _e8273_) + ((4f * _e8193_) * _e8197_))), 0f, (_e8253_ <= 0f));
                                                let _e8304_ = select(((_e8182_ * _e8274_) * ((_e8274_ * _e8274_) + ((4f * _e8194_) * _e8198_))), 0f, (_e8258_ <= 0f));
                                                let _e8306_ = select(((_e8183_ * _e8275_) * ((_e8275_ * _e8275_) + ((4f * _e8195_) * _e8199_))), 0f, (_e8263_ <= 0f));
                                                let _e8308_ = select(((_e8184_ * _e8276_) * ((_e8276_ * _e8276_) + ((4f * _e8196_) * _e8200_))), 0f, (_e8268_ <= 0f));
                                                if (_e8253_ <= 1f) {
                                                    if (_e8258_ <= 1f) {
                                                        let _e8312_ = (_e8263_ <= 1f);
                                                        if _e8312_ {
                                                            phi_19933_ = (_e8268_ <= 1f);
                                                        } else {
                                                            phi_19933_ = bool();
                                                        }
                                                        let _e8315_ = phi_19933_;
                                                        phi_19935_ = _e8315_;
                                                        phi_19936_ = select(true, false, _e8312_);
                                                    } else {
                                                        phi_19935_ = bool();
                                                        phi_19936_ = true;
                                                    }
                                                    let _e8318_ = phi_19935_;
                                                    let _e8320_ = phi_19936_;
                                                    phi_19937_ = _e8318_;
                                                    phi_19938_ = _e8320_;
                                                } else {
                                                    phi_19937_ = bool();
                                                    phi_19938_ = true;
                                                }
                                                let _e8322_ = phi_19937_;
                                                let _e8324_ = phi_19938_;
                                                if select(_e8322_, false, _e8324_) {
                                                    phi_20175_ = type_32_(array<f32, 4>(_e8302_, _e8304_, _e8306_, _e8308_));
                                                } else {
                                                    if (_e8221_ != _e8221_) {
                                                        phi_30086_ = true;
                                                    } else {
                                                        phi_30086_ = (0.000001f >= _e8221_);
                                                    }
                                                    let _e8329_ = phi_30086_;
                                                    let _e8330_ = select(_e8221_, 0.000001f, _e8329_);
                                                    if (_e8222_ != _e8222_) {
                                                        phi_30101_ = true;
                                                    } else {
                                                        phi_30101_ = (0.000001f >= _e8222_);
                                                    }
                                                    let _e8334_ = phi_30101_;
                                                    let _e8335_ = select(_e8222_, 0.000001f, _e8334_);
                                                    if (_e8223_ != _e8223_) {
                                                        phi_30116_ = true;
                                                    } else {
                                                        phi_30116_ = (0.000001f >= _e8223_);
                                                    }
                                                    let _e8339_ = phi_30116_;
                                                    let _e8340_ = select(_e8223_, 0.000001f, _e8339_);
                                                    if (_e8224_ != _e8224_) {
                                                        phi_30131_ = true;
                                                    } else {
                                                        phi_30131_ = (0.000001f >= _e8224_);
                                                    }
                                                    let _e8344_ = phi_30131_;
                                                    let _e8345_ = select(_e8224_, 0.000001f, _e8344_);
                                                    let _e8348_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8330_)));
                                                    let _e8351_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8335_)));
                                                    let _e8354_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8340_)));
                                                    let _e8357_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8345_)));
                                                    let _e8367_ = (_e8348_ + (_e8348_ * (1f - (_e8330_ * _e8348_))));
                                                    let _e8369_ = (_e8351_ + (_e8351_ * (1f - (_e8335_ * _e8351_))));
                                                    let _e8371_ = (_e8354_ + (_e8354_ * (1f - (_e8340_ * _e8354_))));
                                                    let _e8373_ = (_e8357_ + (_e8357_ * (1f - (_e8345_ * _e8357_))));
                                                    phi_20175_ = type_32_(array<f32, 4>(select(select(select(_e8302_, ((select(_e8185_, 0f, _e8204_) * _e8302_) * (_e8367_ + (_e8367_ * (1f - (_e8330_ * _e8367_))))), (select((select(0f, 1f, (-1f <= _e8065_)) * select(0f, 1f, (_e8084_ <= 1f))), 1f, (_e8221_ <= 0.000001f)) <= 0f)), 0f, (1f <= _e8065_)), 0f, (_e8084_ <= -1f)), select(select(select(_e8304_, ((select(_e8186_, 0f, _e8209_) * _e8304_) * (_e8369_ + (_e8369_ * (1f - (_e8335_ * _e8369_))))), (select((select(0f, 1f, (-1f <= _e8070_)) * select(0f, 1f, (_e8088_ <= 1f))), 1f, (_e8222_ <= 0.000001f)) <= 0f)), 0f, (1f <= _e8070_)), 0f, (_e8088_ <= -1f)), select(select(select(_e8306_, ((select(_e8187_, 0f, _e8214_) * _e8306_) * (_e8371_ + (_e8371_ * (1f - (_e8340_ * _e8371_))))), (select((select(0f, 1f, (-1f <= _e8075_)) * select(0f, 1f, (_e8092_ <= 1f))), 1f, (_e8223_ <= 0.000001f)) <= 0f)), 0f, (1f <= _e8075_)), 0f, (_e8092_ <= -1f)), select(select(select(_e8308_, ((select(_e8188_, 0f, _e8219_) * _e8308_) * (_e8373_ + (_e8373_ * (1f - (_e8345_ * _e8373_))))), (select((select(0f, 1f, (-1f <= _e8080_)) * select(0f, 1f, (_e8096_ <= 1f))), 1f, (_e8224_ <= 0.000001f)) <= 0f)), 0f, (1f <= _e8080_)), 0f, (_e8096_ <= -1f))));
                                                }
                                                let _e8454_ = phi_20175_;
                                                phi_20211_ = type_33_(type_32_(array<f32, 4>(((_e7808_ * (1f - _e7098_)) + (_e7098_ * _e8454_.member[0])), ((_e7810_ * (1f - _e7103_)) + (_e7103_ * _e8454_.member[1])), ((_e7812_ * (1f - _e7108_)) + (_e7108_ * _e8454_.member[2])), ((_e7814_ * (1f - _e7113_)) + (_e7113_ * _e8454_.member[3])))), type_32_(_e7860_), type_32_(_e7242_));
                                            }
                                            let _e8489_ = phi_20211_;
                                            let _e8492_ = local_20_;
                                            if _e7074_ {
                                                phi_30146_ = true;
                                            } else {
                                                phi_30146_ = (0f >= _e7067_);
                                            }
                                            let _e8499_ = phi_30146_;
                                            let _e8500_ = select(_e7067_, 0f, _e8499_);
                                            if _e7079_ {
                                                phi_30161_ = true;
                                            } else {
                                                phi_30161_ = (0f >= _e7069_);
                                            }
                                            let _e8503_ = phi_30161_;
                                            let _e8504_ = select(_e7069_, 0f, _e8503_);
                                            if _e7084_ {
                                                phi_30176_ = true;
                                            } else {
                                                phi_30176_ = (0f >= _e7071_);
                                            }
                                            let _e8507_ = phi_30176_;
                                            let _e8508_ = select(_e7071_, 0f, _e8507_);
                                            if _e7089_ {
                                                phi_30191_ = true;
                                            } else {
                                                phi_30191_ = (0f >= _e7073_);
                                            }
                                            let _e8511_ = phi_30191_;
                                            let _e8512_ = select(_e7073_, 0f, _e8511_);
                                            if (_e8500_ != _e8500_) {
                                                phi_30206_ = true;
                                            } else {
                                                phi_30206_ = (1f <= _e8500_);
                                            }
                                            let _e8516_ = phi_30206_;
                                            let _e8517_ = select(_e8500_, 1f, _e8516_);
                                            if (_e8504_ != _e8504_) {
                                                phi_30221_ = true;
                                            } else {
                                                phi_30221_ = (1f <= _e8504_);
                                            }
                                            let _e8521_ = phi_30221_;
                                            let _e8522_ = select(_e8504_, 1f, _e8521_);
                                            if (_e8508_ != _e8508_) {
                                                phi_30236_ = true;
                                            } else {
                                                phi_30236_ = (1f <= _e8508_);
                                            }
                                            let _e8526_ = phi_30236_;
                                            let _e8527_ = select(_e8508_, 1f, _e8526_);
                                            if (_e8512_ != _e8512_) {
                                                phi_30251_ = true;
                                            } else {
                                                phi_30251_ = (1f <= _e8512_);
                                            }
                                            let _e8531_ = phi_30251_;
                                            let _e8532_ = select(_e8512_, 1f, _e8531_);
                                            let _e8546_ = select(0f, _e8492_[0], (bitcast<f32>((bitcast<u32>(_e8492_[0]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e8548_ = select(0f, _e8492_[1], (bitcast<f32>((bitcast<u32>(_e8492_[1]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e8550_ = select(0f, _e8492_[2], (bitcast<f32>((bitcast<u32>(_e8492_[2]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e8552_ = select(0f, _e8492_[3], (bitcast<f32>((bitcast<u32>(_e8492_[3]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e8553_ = (_e8546_ != _e8546_);
                                            if _e8553_ {
                                                phi_30266_ = true;
                                            } else {
                                                phi_30266_ = (-4096f >= _e8546_);
                                            }
                                            let _e8556_ = phi_30266_;
                                            let _e8557_ = select(_e8546_, -4096f, _e8556_);
                                            let _e8558_ = (_e8548_ != _e8548_);
                                            if _e8558_ {
                                                phi_30281_ = true;
                                            } else {
                                                phi_30281_ = (-4096f >= _e8548_);
                                            }
                                            let _e8561_ = phi_30281_;
                                            let _e8562_ = select(_e8548_, -4096f, _e8561_);
                                            let _e8563_ = (_e8550_ != _e8550_);
                                            if _e8563_ {
                                                phi_30296_ = true;
                                            } else {
                                                phi_30296_ = (-4096f >= _e8550_);
                                            }
                                            let _e8566_ = phi_30296_;
                                            let _e8567_ = select(_e8550_, -4096f, _e8566_);
                                            let _e8568_ = (_e8552_ != _e8552_);
                                            if _e8568_ {
                                                phi_30311_ = true;
                                            } else {
                                                phi_30311_ = (-4096f >= _e8552_);
                                            }
                                            let _e8571_ = phi_30311_;
                                            let _e8572_ = select(_e8552_, -4096f, _e8571_);
                                            if (_e8557_ != _e8557_) {
                                                phi_30326_ = true;
                                            } else {
                                                phi_30326_ = (4096f <= _e8557_);
                                            }
                                            let _e8576_ = phi_30326_;
                                            let _e8577_ = select(_e8557_, 4096f, _e8576_);
                                            if (_e8562_ != _e8562_) {
                                                phi_30341_ = true;
                                            } else {
                                                phi_30341_ = (4096f <= _e8562_);
                                            }
                                            let _e8581_ = phi_30341_;
                                            let _e8582_ = select(_e8562_, 4096f, _e8581_);
                                            if (_e8567_ != _e8567_) {
                                                phi_30356_ = true;
                                            } else {
                                                phi_30356_ = (4096f <= _e8567_);
                                            }
                                            let _e8586_ = phi_30356_;
                                            let _e8587_ = select(_e8567_, 4096f, _e8586_);
                                            if (_e8572_ != _e8572_) {
                                                phi_30371_ = true;
                                            } else {
                                                phi_30371_ = (4096f <= _e8572_);
                                            }
                                            let _e8591_ = phi_30371_;
                                            let _e8592_ = select(_e8572_, 4096f, _e8591_);
                                            let _e8614_ = select(0f, _e6957_.member[0], (bitcast<f32>((bitcast<u32>(_e6957_.member[0]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e8616_ = select(0f, _e6957_.member[1], (bitcast<f32>((bitcast<u32>(_e6957_.member[1]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e8618_ = select(0f, _e6957_.member[2], (bitcast<f32>((bitcast<u32>(_e6957_.member[2]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e8620_ = select(0f, _e6957_.member[3], (bitcast<f32>((bitcast<u32>(_e6957_.member[3]) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            if (_e8614_ != _e8614_) {
                                                phi_30386_ = true;
                                            } else {
                                                phi_30386_ = (-4096f >= _e8614_);
                                            }
                                            let _e8624_ = phi_30386_;
                                            let _e8625_ = select(_e8614_, -4096f, _e8624_);
                                            if (_e8616_ != _e8616_) {
                                                phi_30401_ = true;
                                            } else {
                                                phi_30401_ = (-4096f >= _e8616_);
                                            }
                                            let _e8629_ = phi_30401_;
                                            let _e8630_ = select(_e8616_, -4096f, _e8629_);
                                            if (_e8618_ != _e8618_) {
                                                phi_30416_ = true;
                                            } else {
                                                phi_30416_ = (-4096f >= _e8618_);
                                            }
                                            let _e8634_ = phi_30416_;
                                            let _e8635_ = select(_e8618_, -4096f, _e8634_);
                                            if (_e8620_ != _e8620_) {
                                                phi_30431_ = true;
                                            } else {
                                                phi_30431_ = (-4096f >= _e8620_);
                                            }
                                            let _e8639_ = phi_30431_;
                                            let _e8640_ = select(_e8620_, -4096f, _e8639_);
                                            if (_e8625_ != _e8625_) {
                                                phi_30446_ = true;
                                            } else {
                                                phi_30446_ = (4096f <= _e8625_);
                                            }
                                            let _e8644_ = phi_30446_;
                                            let _e8645_ = select(_e8625_, 4096f, _e8644_);
                                            if (_e8630_ != _e8630_) {
                                                phi_30461_ = true;
                                            } else {
                                                phi_30461_ = (4096f <= _e8630_);
                                            }
                                            let _e8649_ = phi_30461_;
                                            let _e8650_ = select(_e8630_, 4096f, _e8649_);
                                            if (_e8635_ != _e8635_) {
                                                phi_30476_ = true;
                                            } else {
                                                phi_30476_ = (4096f <= _e8635_);
                                            }
                                            let _e8654_ = phi_30476_;
                                            let _e8655_ = select(_e8635_, 4096f, _e8654_);
                                            if (_e8640_ != _e8640_) {
                                                phi_30491_ = true;
                                            } else {
                                                phi_30491_ = (4096f <= _e8640_);
                                            }
                                            let _e8659_ = phi_30491_;
                                            let _e8660_ = select(_e8640_, 4096f, _e8659_);
                                            let _e8661_ = array<f32, 4>(_e8645_, _e8650_, _e8655_, _e8660_);
                                            let _e8662_ = (_e8645_ * _e8645_);
                                            let _e8663_ = (_e8650_ * _e8650_);
                                            let _e8664_ = (_e8655_ * _e8655_);
                                            let _e8665_ = (_e8660_ * _e8660_);
                                            let _e8666_ = (_e8577_ * _e8577_);
                                            let _e8667_ = (_e8582_ * _e8582_);
                                            let _e8668_ = (_e8587_ * _e8587_);
                                            let _e8669_ = (_e8592_ * _e8592_);
                                            let _e8670_ = (1f + _e8662_);
                                            let _e8671_ = (1f + _e8663_);
                                            let _e8672_ = (1f + _e8664_);
                                            let _e8673_ = (1f + _e8665_);
                                            let _e8674_ = (1f + _e8666_);
                                            let _e8675_ = (1f + _e8667_);
                                            let _e8676_ = (1f + _e8668_);
                                            let _e8677_ = (1f + _e8669_);
                                            if (_e8670_ != _e8670_) {
                                                phi_30506_ = true;
                                            } else {
                                                phi_30506_ = (0.000000000001f >= _e8670_);
                                            }
                                            let _e8681_ = phi_30506_;
                                            let _e8682_ = select(_e8670_, 0.000000000001f, _e8681_);
                                            if (_e8671_ != _e8671_) {
                                                phi_30521_ = true;
                                            } else {
                                                phi_30521_ = (0.000000000001f >= _e8671_);
                                            }
                                            let _e8686_ = phi_30521_;
                                            let _e8687_ = select(_e8671_, 0.000000000001f, _e8686_);
                                            if (_e8672_ != _e8672_) {
                                                phi_30536_ = true;
                                            } else {
                                                phi_30536_ = (0.000000000001f >= _e8672_);
                                            }
                                            let _e8691_ = phi_30536_;
                                            let _e8692_ = select(_e8672_, 0.000000000001f, _e8691_);
                                            if (_e8673_ != _e8673_) {
                                                phi_30551_ = true;
                                            } else {
                                                phi_30551_ = (0.000000000001f >= _e8673_);
                                            }
                                            let _e8696_ = phi_30551_;
                                            let _e8697_ = select(_e8673_, 0.000000000001f, _e8696_);
                                            let _e8698_ = (_e8682_ * 0.5f);
                                            let _e8699_ = (_e8687_ * 0.5f);
                                            let _e8700_ = (_e8692_ * 0.5f);
                                            let _e8701_ = (_e8697_ * 0.5f);
                                            let _e8706_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e8682_) >> bitcast<u32>(1i))));
                                            let _e8711_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e8687_) >> bitcast<u32>(1i))));
                                            let _e8716_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e8692_) >> bitcast<u32>(1i))));
                                            let _e8721_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e8697_) >> bitcast<u32>(1i))));
                                            let _e8734_ = (_e8706_ * (1.5f - (_e8698_ * (_e8706_ * _e8706_))));
                                            let _e8735_ = (_e8711_ * (1.5f - (_e8699_ * (_e8711_ * _e8711_))));
                                            let _e8736_ = (_e8716_ * (1.5f - (_e8700_ * (_e8716_ * _e8716_))));
                                            let _e8737_ = (_e8721_ * (1.5f - (_e8701_ * (_e8721_ * _e8721_))));
                                            let _e8750_ = (_e8734_ * (1.5f - (_e8698_ * (_e8734_ * _e8734_))));
                                            let _e8751_ = (_e8735_ * (1.5f - (_e8699_ * (_e8735_ * _e8735_))));
                                            let _e8752_ = (_e8736_ * (1.5f - (_e8700_ * (_e8736_ * _e8736_))));
                                            let _e8753_ = (_e8737_ * (1.5f - (_e8701_ * (_e8737_ * _e8737_))));
                                            let _e8766_ = (_e8750_ * (1.5f - (_e8698_ * (_e8750_ * _e8750_))));
                                            let _e8767_ = (_e8751_ * (1.5f - (_e8699_ * (_e8751_ * _e8751_))));
                                            let _e8768_ = (_e8752_ * (1.5f - (_e8700_ * (_e8752_ * _e8752_))));
                                            let _e8769_ = (_e8753_ * (1.5f - (_e8701_ * (_e8753_ * _e8753_))));
                                            if (_e8674_ != _e8674_) {
                                                phi_30566_ = true;
                                            } else {
                                                phi_30566_ = (0.000000000001f >= _e8674_);
                                            }
                                            let _e8773_ = phi_30566_;
                                            let _e8774_ = select(_e8674_, 0.000000000001f, _e8773_);
                                            if (_e8675_ != _e8675_) {
                                                phi_30581_ = true;
                                            } else {
                                                phi_30581_ = (0.000000000001f >= _e8675_);
                                            }
                                            let _e8778_ = phi_30581_;
                                            let _e8779_ = select(_e8675_, 0.000000000001f, _e8778_);
                                            if (_e8676_ != _e8676_) {
                                                phi_30596_ = true;
                                            } else {
                                                phi_30596_ = (0.000000000001f >= _e8676_);
                                            }
                                            let _e8783_ = phi_30596_;
                                            let _e8784_ = select(_e8676_, 0.000000000001f, _e8783_);
                                            if (_e8677_ != _e8677_) {
                                                phi_30611_ = true;
                                            } else {
                                                phi_30611_ = (0.000000000001f >= _e8677_);
                                            }
                                            let _e8788_ = phi_30611_;
                                            let _e8789_ = select(_e8677_, 0.000000000001f, _e8788_);
                                            let _e8790_ = (_e8774_ * 0.5f);
                                            let _e8791_ = (_e8779_ * 0.5f);
                                            let _e8792_ = (_e8784_ * 0.5f);
                                            let _e8793_ = (_e8789_ * 0.5f);
                                            let _e8798_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e8774_) >> bitcast<u32>(1i))));
                                            let _e8803_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e8779_) >> bitcast<u32>(1i))));
                                            let _e8808_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e8784_) >> bitcast<u32>(1i))));
                                            let _e8813_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e8789_) >> bitcast<u32>(1i))));
                                            let _e8826_ = (_e8798_ * (1.5f - (_e8790_ * (_e8798_ * _e8798_))));
                                            let _e8827_ = (_e8803_ * (1.5f - (_e8791_ * (_e8803_ * _e8803_))));
                                            let _e8828_ = (_e8808_ * (1.5f - (_e8792_ * (_e8808_ * _e8808_))));
                                            let _e8829_ = (_e8813_ * (1.5f - (_e8793_ * (_e8813_ * _e8813_))));
                                            let _e8842_ = (_e8826_ * (1.5f - (_e8790_ * (_e8826_ * _e8826_))));
                                            let _e8843_ = (_e8827_ * (1.5f - (_e8791_ * (_e8827_ * _e8827_))));
                                            let _e8844_ = (_e8828_ * (1.5f - (_e8792_ * (_e8828_ * _e8828_))));
                                            let _e8845_ = (_e8829_ * (1.5f - (_e8793_ * (_e8829_ * _e8829_))));
                                            let _e8858_ = (_e8842_ * (1.5f - (_e8790_ * (_e8842_ * _e8842_))));
                                            let _e8859_ = (_e8843_ * (1.5f - (_e8791_ * (_e8843_ * _e8843_))));
                                            let _e8860_ = (_e8844_ * (1.5f - (_e8792_ * (_e8844_ * _e8844_))));
                                            let _e8861_ = (_e8845_ * (1.5f - (_e8793_ * (_e8845_ * _e8845_))));
                                            let _e8862_ = (_e8670_ * _e8766_);
                                            let _e8863_ = (_e8671_ * _e8767_);
                                            let _e8864_ = (_e8672_ * _e8768_);
                                            let _e8865_ = (_e8673_ * _e8769_);
                                            let _e8866_ = (_e8674_ * _e8858_);
                                            let _e8867_ = (_e8675_ * _e8859_);
                                            let _e8868_ = (_e8676_ * _e8860_);
                                            let _e8869_ = (_e8677_ * _e8861_);
                                            let _e8870_ = (_e8862_ + 1f);
                                            let _e8871_ = (_e8863_ + 1f);
                                            let _e8872_ = (_e8864_ + 1f);
                                            let _e8873_ = (_e8865_ + 1f);
                                            let _e8876_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8870_)));
                                            let _e8879_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8871_)));
                                            let _e8882_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8872_)));
                                            let _e8885_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8873_)));
                                            let _e8895_ = (_e8876_ + (_e8876_ * (1f - (_e8870_ * _e8876_))));
                                            let _e8897_ = (_e8879_ + (_e8879_ * (1f - (_e8871_ * _e8879_))));
                                            let _e8899_ = (_e8882_ + (_e8882_ * (1f - (_e8872_ * _e8882_))));
                                            let _e8901_ = (_e8885_ + (_e8885_ * (1f - (_e8873_ * _e8885_))));
                                            let _e8911_ = (_e8895_ + (_e8895_ * (1f - (_e8870_ * _e8895_))));
                                            let _e8913_ = (_e8897_ + (_e8897_ * (1f - (_e8871_ * _e8897_))));
                                            let _e8915_ = (_e8899_ + (_e8899_ * (1f - (_e8872_ * _e8899_))));
                                            let _e8917_ = (_e8901_ + (_e8901_ * (1f - (_e8873_ * _e8901_))));
                                            let _e8934_ = (_e8662_ * (_e8911_ + (_e8911_ * (1f - (_e8870_ * _e8911_)))));
                                            let _e8935_ = (_e8663_ * (_e8913_ + (_e8913_ * (1f - (_e8871_ * _e8913_)))));
                                            let _e8936_ = (_e8664_ * (_e8915_ + (_e8915_ * (1f - (_e8872_ * _e8915_)))));
                                            let _e8937_ = (_e8665_ * (_e8917_ + (_e8917_ * (1f - (_e8873_ * _e8917_)))));
                                            let _e8938_ = (_e8866_ + 1f);
                                            let _e8939_ = (_e8867_ + 1f);
                                            let _e8940_ = (_e8868_ + 1f);
                                            let _e8941_ = (_e8869_ + 1f);
                                            let _e8944_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8938_)));
                                            let _e8947_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8939_)));
                                            let _e8950_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8940_)));
                                            let _e8953_ = bitcast<f32>((2129859011u - bitcast<u32>(_e8941_)));
                                            let _e8963_ = (_e8944_ + (_e8944_ * (1f - (_e8938_ * _e8944_))));
                                            let _e8965_ = (_e8947_ + (_e8947_ * (1f - (_e8939_ * _e8947_))));
                                            let _e8967_ = (_e8950_ + (_e8950_ * (1f - (_e8940_ * _e8950_))));
                                            let _e8969_ = (_e8953_ + (_e8953_ * (1f - (_e8941_ * _e8953_))));
                                            let _e8979_ = (_e8963_ + (_e8963_ * (1f - (_e8938_ * _e8963_))));
                                            let _e8981_ = (_e8965_ + (_e8965_ * (1f - (_e8939_ * _e8965_))));
                                            let _e8983_ = (_e8967_ + (_e8967_ * (1f - (_e8940_ * _e8967_))));
                                            let _e8985_ = (_e8969_ + (_e8969_ * (1f - (_e8941_ * _e8969_))));
                                            let _e9002_ = (_e8666_ * (_e8979_ + (_e8979_ * (1f - (_e8938_ * _e8979_)))));
                                            let _e9003_ = (_e8667_ * (_e8981_ + (_e8981_ * (1f - (_e8939_ * _e8981_)))));
                                            let _e9004_ = (_e8668_ * (_e8983_ + (_e8983_ * (1f - (_e8940_ * _e8983_)))));
                                            let _e9005_ = (_e8669_ * (_e8985_ + (_e8985_ * (1f - (_e8941_ * _e8985_)))));
                                            let _e9006_ = (_e8862_ + _e8866_);
                                            let _e9007_ = (_e8863_ + _e8867_);
                                            let _e9008_ = (_e8864_ + _e8868_);
                                            let _e9009_ = (_e8865_ + _e8869_);
                                            let _e9012_ = bitcast<f32>((2129859011u - bitcast<u32>(_e9006_)));
                                            let _e9015_ = bitcast<f32>((2129859011u - bitcast<u32>(_e9007_)));
                                            let _e9018_ = bitcast<f32>((2129859011u - bitcast<u32>(_e9008_)));
                                            let _e9021_ = bitcast<f32>((2129859011u - bitcast<u32>(_e9009_)));
                                            let _e9031_ = (_e9012_ + (_e9012_ * (1f - (_e9006_ * _e9012_))));
                                            let _e9033_ = (_e9015_ + (_e9015_ * (1f - (_e9007_ * _e9015_))));
                                            let _e9035_ = (_e9018_ + (_e9018_ * (1f - (_e9008_ * _e9018_))));
                                            let _e9037_ = (_e9021_ + (_e9021_ * (1f - (_e9009_ * _e9021_))));
                                            let _e9047_ = (_e9031_ + (_e9031_ * (1f - (_e9006_ * _e9031_))));
                                            let _e9049_ = (_e9033_ + (_e9033_ * (1f - (_e9007_ * _e9033_))));
                                            let _e9051_ = (_e9035_ + (_e9035_ * (1f - (_e9008_ * _e9035_))));
                                            let _e9053_ = (_e9037_ + (_e9037_ * (1f - (_e9009_ * _e9037_))));
                                            let _e9063_ = (_e9047_ + (_e9047_ * (1f - (_e9006_ * _e9047_))));
                                            let _e9065_ = (_e9049_ + (_e9049_ * (1f - (_e9007_ * _e9049_))));
                                            let _e9067_ = (_e9051_ + (_e9051_ * (1f - (_e9008_ * _e9051_))));
                                            let _e9069_ = (_e9053_ + (_e9053_ * (1f - (_e9009_ * _e9053_))));
                                            let _e9090_ = (((_e8645_ + _e8577_) * _e9063_) * (1f + (0.5f * (_e8766_ * _e8858_))));
                                            let _e9091_ = (((_e8650_ + _e8582_) * _e9065_) * (1f + (0.5f * (_e8767_ * _e8859_))));
                                            let _e9092_ = (((_e8655_ + _e8587_) * _e9067_) * (1f + (0.5f * (_e8768_ * _e8860_))));
                                            let _e9093_ = (((_e8660_ + _e8592_) * _e9069_) * (1f + (0.5f * (_e8769_ * _e8861_))));
                                            let _e9094_ = (_e8934_ + _e9002_);
                                            let _e9095_ = (_e8935_ + _e9003_);
                                            let _e9096_ = (_e8936_ + _e9004_);
                                            let _e9097_ = (_e8937_ + _e9005_);
                                            let _e9138_ = ((((((_e9094_ * (2f + _e9094_)) + ((_e8934_ * _e9002_) * (1f + _e9094_))) + (_e8645_ * _e8577_)) * _e9063_) * _e8766_) * _e8858_);
                                            let _e9139_ = ((((((_e9095_ * (2f + _e9095_)) + ((_e8935_ * _e9003_) * (1f + _e9095_))) + (_e8650_ * _e8582_)) * _e9065_) * _e8767_) * _e8859_);
                                            let _e9140_ = ((((((_e9096_ * (2f + _e9096_)) + ((_e8936_ * _e9004_) * (1f + _e9096_))) + (_e8655_ * _e8587_)) * _e9067_) * _e8768_) * _e8860_);
                                            let _e9141_ = ((((((_e9097_ * (2f + _e9097_)) + ((_e8937_ * _e9005_) * (1f + _e9097_))) + (_e8660_ * _e8592_)) * _e9069_) * _e8769_) * _e8861_);
                                            let _e9144_ = bitcast<f32>((bitcast<u32>(_e8577_) & 2147483647u));
                                            let _e9147_ = bitcast<f32>((bitcast<u32>(_e8582_) & 2147483647u));
                                            let _e9150_ = bitcast<f32>((bitcast<u32>(_e8587_) & 2147483647u));
                                            let _e9153_ = bitcast<f32>((bitcast<u32>(_e8592_) & 2147483647u));
                                            let _e9156_ = bitcast<f32>((bitcast<u32>(_e8645_) & 2147483647u));
                                            let _e9159_ = bitcast<f32>((bitcast<u32>(_e8650_) & 2147483647u));
                                            let _e9162_ = bitcast<f32>((bitcast<u32>(_e8655_) & 2147483647u));
                                            let _e9165_ = bitcast<f32>((bitcast<u32>(_e8660_) & 2147483647u));
                                            if (_e9144_ != _e9144_) {
                                                phi_30626_ = true;
                                            } else {
                                                phi_30626_ = (_e9156_ >= _e9144_);
                                            }
                                            let _e9169_ = phi_30626_;
                                            if (_e9147_ != _e9147_) {
                                                phi_30641_ = true;
                                            } else {
                                                phi_30641_ = (_e9159_ >= _e9147_);
                                            }
                                            let _e9174_ = phi_30641_;
                                            if (_e9150_ != _e9150_) {
                                                phi_30656_ = true;
                                            } else {
                                                phi_30656_ = (_e9162_ >= _e9150_);
                                            }
                                            let _e9179_ = phi_30656_;
                                            if (_e9153_ != _e9153_) {
                                                phi_30671_ = true;
                                            } else {
                                                phi_30671_ = (_e9165_ >= _e9153_);
                                            }
                                            let _e9184_ = phi_30671_;
                                            if (_e9090_ != _e9090_) {
                                                phi_30686_ = true;
                                            } else {
                                                phi_30686_ = (-1f >= _e9090_);
                                            }
                                            let _e9189_ = phi_30686_;
                                            let _e9190_ = select(_e9090_, -1f, _e9189_);
                                            if (_e9091_ != _e9091_) {
                                                phi_30701_ = true;
                                            } else {
                                                phi_30701_ = (-1f >= _e9091_);
                                            }
                                            let _e9194_ = phi_30701_;
                                            let _e9195_ = select(_e9091_, -1f, _e9194_);
                                            if (_e9092_ != _e9092_) {
                                                phi_30716_ = true;
                                            } else {
                                                phi_30716_ = (-1f >= _e9092_);
                                            }
                                            let _e9199_ = phi_30716_;
                                            let _e9200_ = select(_e9092_, -1f, _e9199_);
                                            if (_e9093_ != _e9093_) {
                                                phi_30731_ = true;
                                            } else {
                                                phi_30731_ = (-1f >= _e9093_);
                                            }
                                            let _e9204_ = phi_30731_;
                                            let _e9205_ = select(_e9093_, -1f, _e9204_);
                                            if (_e9190_ != _e9190_) {
                                                phi_30746_ = true;
                                            } else {
                                                phi_30746_ = (1f <= _e9190_);
                                            }
                                            let _e9209_ = phi_30746_;
                                            if (_e9195_ != _e9195_) {
                                                phi_30761_ = true;
                                            } else {
                                                phi_30761_ = (1f <= _e9195_);
                                            }
                                            let _e9214_ = phi_30761_;
                                            if (_e9200_ != _e9200_) {
                                                phi_30776_ = true;
                                            } else {
                                                phi_30776_ = (1f <= _e9200_);
                                            }
                                            let _e9219_ = phi_30776_;
                                            if (_e9205_ != _e9205_) {
                                                phi_30791_ = true;
                                            } else {
                                                phi_30791_ = (1f <= _e9205_);
                                            }
                                            let _e9224_ = phi_30791_;
                                            let _e9226_ = (select(_e9144_, _e9156_, _e9169_) <= 0f);
                                            let _e9227_ = select(select(_e9190_, 1f, _e9209_), 0f, _e9226_);
                                            let _e9228_ = (select(_e9147_, _e9159_, _e9174_) <= 0f);
                                            let _e9229_ = select(select(_e9195_, 1f, _e9214_), 0f, _e9228_);
                                            let _e9230_ = (select(_e9150_, _e9162_, _e9179_) <= 0f);
                                            let _e9231_ = select(select(_e9200_, 1f, _e9219_), 0f, _e9230_);
                                            let _e9232_ = (select(_e9153_, _e9165_, _e9184_) <= 0f);
                                            let _e9233_ = select(select(_e9205_, 1f, _e9224_), 0f, _e9232_);
                                            if (_e9138_ != _e9138_) {
                                                phi_30806_ = true;
                                            } else {
                                                phi_30806_ = (0f >= _e9138_);
                                            }
                                            let _e9238_ = phi_30806_;
                                            let _e9239_ = select(_e9138_, 0f, _e9238_);
                                            if (_e9139_ != _e9139_) {
                                                phi_30821_ = true;
                                            } else {
                                                phi_30821_ = (0f >= _e9139_);
                                            }
                                            let _e9243_ = phi_30821_;
                                            let _e9244_ = select(_e9139_, 0f, _e9243_);
                                            if (_e9140_ != _e9140_) {
                                                phi_30836_ = true;
                                            } else {
                                                phi_30836_ = (0f >= _e9140_);
                                            }
                                            let _e9248_ = phi_30836_;
                                            let _e9249_ = select(_e9140_, 0f, _e9248_);
                                            if (_e9141_ != _e9141_) {
                                                phi_30851_ = true;
                                            } else {
                                                phi_30851_ = (0f >= _e9141_);
                                            }
                                            let _e9253_ = phi_30851_;
                                            let _e9254_ = select(_e9141_, 0f, _e9253_);
                                            if (_e9239_ != _e9239_) {
                                                phi_30866_ = true;
                                            } else {
                                                phi_30866_ = (1f <= _e9239_);
                                            }
                                            let _e9258_ = phi_30866_;
                                            if (_e9244_ != _e9244_) {
                                                phi_30881_ = true;
                                            } else {
                                                phi_30881_ = (1f <= _e9244_);
                                            }
                                            let _e9263_ = phi_30881_;
                                            if (_e9249_ != _e9249_) {
                                                phi_30896_ = true;
                                            } else {
                                                phi_30896_ = (1f <= _e9249_);
                                            }
                                            let _e9268_ = phi_30896_;
                                            if (_e9254_ != _e9254_) {
                                                phi_30911_ = true;
                                            } else {
                                                phi_30911_ = (1f <= _e9254_);
                                            }
                                            let _e9273_ = phi_30911_;
                                            let _e9279_ = array<f32, 4>(select(select(_e9239_, 1f, _e9258_), 0f, _e9226_), select(select(_e9244_, 1f, _e9263_), 0f, _e9228_), select(select(_e9249_, 1f, _e9268_), 0f, _e9230_), select(select(_e9254_, 1f, _e9273_), 0f, _e9232_));
                                            if (_e8517_ <= 0f) {
                                                if (_e8522_ <= 0f) {
                                                    let _e9282_ = (_e8527_ <= 0f);
                                                    if _e9282_ {
                                                        phi_20930_ = (_e8532_ <= 0f);
                                                    } else {
                                                        phi_20930_ = bool();
                                                    }
                                                    let _e9285_ = phi_20930_;
                                                    phi_20932_ = _e9285_;
                                                    phi_20933_ = select(true, false, _e9282_);
                                                } else {
                                                    phi_20932_ = bool();
                                                    phi_20933_ = true;
                                                }
                                                let _e9288_ = phi_20932_;
                                                let _e9290_ = phi_20933_;
                                                phi_20934_ = _e9288_;
                                                phi_20935_ = _e9290_;
                                            } else {
                                                phi_20934_ = bool();
                                                phi_20935_ = true;
                                            }
                                            let _e9292_ = phi_20934_;
                                            let _e9294_ = phi_20935_;
                                            if select(_e9292_, false, _e9294_) {
                                                phi_21649_ = type_33_(type_32_(array<f32, 4>(_e9227_, _e9229_, _e9231_, _e9233_)), type_32_(_e9279_), type_32_(_e8661_));
                                            } else {
                                                if _e8553_ {
                                                    phi_30926_ = true;
                                                } else {
                                                    phi_30926_ = (-4096f >= _e8546_);
                                                }
                                                let _e9298_ = phi_30926_;
                                                let _e9299_ = select(_e8546_, -4096f, _e9298_);
                                                if _e8558_ {
                                                    phi_30941_ = true;
                                                } else {
                                                    phi_30941_ = (-4096f >= _e8548_);
                                                }
                                                let _e9302_ = phi_30941_;
                                                let _e9303_ = select(_e8548_, -4096f, _e9302_);
                                                if _e8563_ {
                                                    phi_30956_ = true;
                                                } else {
                                                    phi_30956_ = (-4096f >= _e8550_);
                                                }
                                                let _e9306_ = phi_30956_;
                                                let _e9307_ = select(_e8550_, -4096f, _e9306_);
                                                if _e8568_ {
                                                    phi_30971_ = true;
                                                } else {
                                                    phi_30971_ = (-4096f >= _e8552_);
                                                }
                                                let _e9310_ = phi_30971_;
                                                let _e9311_ = select(_e8552_, -4096f, _e9310_);
                                                if (_e9299_ != _e9299_) {
                                                    phi_30986_ = true;
                                                } else {
                                                    phi_30986_ = (4096f <= _e9299_);
                                                }
                                                let _e9315_ = phi_30986_;
                                                let _e9316_ = select(_e9299_, 4096f, _e9315_);
                                                if (_e9303_ != _e9303_) {
                                                    phi_31001_ = true;
                                                } else {
                                                    phi_31001_ = (4096f <= _e9303_);
                                                }
                                                let _e9320_ = phi_31001_;
                                                let _e9321_ = select(_e9303_, 4096f, _e9320_);
                                                if (_e9307_ != _e9307_) {
                                                    phi_31016_ = true;
                                                } else {
                                                    phi_31016_ = (4096f <= _e9307_);
                                                }
                                                let _e9325_ = phi_31016_;
                                                let _e9326_ = select(_e9307_, 4096f, _e9325_);
                                                if (_e9311_ != _e9311_) {
                                                    phi_31031_ = true;
                                                } else {
                                                    phi_31031_ = (4096f <= _e9311_);
                                                }
                                                let _e9330_ = phi_31031_;
                                                let _e9331_ = select(_e9311_, 4096f, _e9330_);
                                                let _e9345_ = select(0f, _e9316_, (bitcast<f32>((bitcast<u32>(_e9316_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                let _e9347_ = select(0f, _e9321_, (bitcast<f32>((bitcast<u32>(_e9321_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                let _e9349_ = select(0f, _e9326_, (bitcast<f32>((bitcast<u32>(_e9326_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                let _e9351_ = select(0f, _e9331_, (bitcast<f32>((bitcast<u32>(_e9331_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                if (_e9345_ != _e9345_) {
                                                    phi_31046_ = true;
                                                } else {
                                                    phi_31046_ = (-1000000000000000000f >= _e9345_);
                                                }
                                                let _e9355_ = phi_31046_;
                                                let _e9356_ = select(_e9345_, -1000000000000000000f, _e9355_);
                                                if (_e9347_ != _e9347_) {
                                                    phi_31061_ = true;
                                                } else {
                                                    phi_31061_ = (-1000000000000000000f >= _e9347_);
                                                }
                                                let _e9360_ = phi_31061_;
                                                let _e9361_ = select(_e9347_, -1000000000000000000f, _e9360_);
                                                if (_e9349_ != _e9349_) {
                                                    phi_31076_ = true;
                                                } else {
                                                    phi_31076_ = (-1000000000000000000f >= _e9349_);
                                                }
                                                let _e9365_ = phi_31076_;
                                                let _e9366_ = select(_e9349_, -1000000000000000000f, _e9365_);
                                                if (_e9351_ != _e9351_) {
                                                    phi_31091_ = true;
                                                } else {
                                                    phi_31091_ = (-1000000000000000000f >= _e9351_);
                                                }
                                                let _e9370_ = phi_31091_;
                                                let _e9371_ = select(_e9351_, -1000000000000000000f, _e9370_);
                                                if (_e9356_ != _e9356_) {
                                                    phi_31106_ = true;
                                                } else {
                                                    phi_31106_ = (1000000000000000000f <= _e9356_);
                                                }
                                                let _e9375_ = phi_31106_;
                                                let _e9376_ = select(_e9356_, 1000000000000000000f, _e9375_);
                                                if (_e9361_ != _e9361_) {
                                                    phi_31121_ = true;
                                                } else {
                                                    phi_31121_ = (1000000000000000000f <= _e9361_);
                                                }
                                                let _e9380_ = phi_31121_;
                                                let _e9381_ = select(_e9361_, 1000000000000000000f, _e9380_);
                                                if (_e9366_ != _e9366_) {
                                                    phi_31136_ = true;
                                                } else {
                                                    phi_31136_ = (1000000000000000000f <= _e9366_);
                                                }
                                                let _e9385_ = phi_31136_;
                                                let _e9386_ = select(_e9366_, 1000000000000000000f, _e9385_);
                                                if (_e9371_ != _e9371_) {
                                                    phi_31151_ = true;
                                                } else {
                                                    phi_31151_ = (1000000000000000000f <= _e9371_);
                                                }
                                                let _e9390_ = phi_31151_;
                                                let _e9391_ = select(_e9371_, 1000000000000000000f, _e9390_);
                                                let _e9405_ = select(_e9376_, 0f, (bitcast<f32>((bitcast<u32>(_e9376_) & 2147483647u)) <= 0f));
                                                let _e9407_ = select(_e9381_, 0f, (bitcast<f32>((bitcast<u32>(_e9381_) & 2147483647u)) <= 0f));
                                                let _e9409_ = select(_e9386_, 0f, (bitcast<f32>((bitcast<u32>(_e9386_) & 2147483647u)) <= 0f));
                                                let _e9411_ = select(_e9391_, 0f, (bitcast<f32>((bitcast<u32>(_e9391_) & 2147483647u)) <= 0f));
                                                let _e9413_ = select(0f, _e8645_, (_e9156_ <= 340282350000000000000000000000000000000f));
                                                let _e9415_ = select(0f, _e8650_, (_e9159_ <= 340282350000000000000000000000000000000f));
                                                let _e9417_ = select(0f, _e8655_, (_e9162_ <= 340282350000000000000000000000000000000f));
                                                let _e9419_ = select(0f, _e8660_, (_e9165_ <= 340282350000000000000000000000000000000f));
                                                if (_e9413_ != _e9413_) {
                                                    phi_31166_ = true;
                                                } else {
                                                    phi_31166_ = (-1000000000000000000f >= _e9413_);
                                                }
                                                let _e9423_ = phi_31166_;
                                                let _e9424_ = select(_e9413_, -1000000000000000000f, _e9423_);
                                                if (_e9415_ != _e9415_) {
                                                    phi_31181_ = true;
                                                } else {
                                                    phi_31181_ = (-1000000000000000000f >= _e9415_);
                                                }
                                                let _e9428_ = phi_31181_;
                                                let _e9429_ = select(_e9415_, -1000000000000000000f, _e9428_);
                                                if (_e9417_ != _e9417_) {
                                                    phi_31196_ = true;
                                                } else {
                                                    phi_31196_ = (-1000000000000000000f >= _e9417_);
                                                }
                                                let _e9433_ = phi_31196_;
                                                let _e9434_ = select(_e9417_, -1000000000000000000f, _e9433_);
                                                if (_e9419_ != _e9419_) {
                                                    phi_31211_ = true;
                                                } else {
                                                    phi_31211_ = (-1000000000000000000f >= _e9419_);
                                                }
                                                let _e9438_ = phi_31211_;
                                                let _e9439_ = select(_e9419_, -1000000000000000000f, _e9438_);
                                                if (_e9424_ != _e9424_) {
                                                    phi_31226_ = true;
                                                } else {
                                                    phi_31226_ = (1000000000000000000f <= _e9424_);
                                                }
                                                let _e9443_ = phi_31226_;
                                                let _e9444_ = select(_e9424_, 1000000000000000000f, _e9443_);
                                                if (_e9429_ != _e9429_) {
                                                    phi_31241_ = true;
                                                } else {
                                                    phi_31241_ = (1000000000000000000f <= _e9429_);
                                                }
                                                let _e9448_ = phi_31241_;
                                                let _e9449_ = select(_e9429_, 1000000000000000000f, _e9448_);
                                                if (_e9434_ != _e9434_) {
                                                    phi_31256_ = true;
                                                } else {
                                                    phi_31256_ = (1000000000000000000f <= _e9434_);
                                                }
                                                let _e9453_ = phi_31256_;
                                                let _e9454_ = select(_e9434_, 1000000000000000000f, _e9453_);
                                                if (_e9439_ != _e9439_) {
                                                    phi_31271_ = true;
                                                } else {
                                                    phi_31271_ = (1000000000000000000f <= _e9439_);
                                                }
                                                let _e9458_ = phi_31271_;
                                                let _e9459_ = select(_e9439_, 1000000000000000000f, _e9458_);
                                                let _e9473_ = select(_e9444_, 0f, (bitcast<f32>((bitcast<u32>(_e9444_) & 2147483647u)) <= 0f));
                                                let _e9475_ = select(_e9449_, 0f, (bitcast<f32>((bitcast<u32>(_e9449_) & 2147483647u)) <= 0f));
                                                let _e9477_ = select(_e9454_, 0f, (bitcast<f32>((bitcast<u32>(_e9454_) & 2147483647u)) <= 0f));
                                                let _e9479_ = select(_e9459_, 0f, (bitcast<f32>((bitcast<u32>(_e9459_) & 2147483647u)) <= 0f));
                                                let _e9480_ = (_e9405_ != _e9405_);
                                                if _e9480_ {
                                                    phi_31286_ = true;
                                                } else {
                                                    phi_31286_ = (_e9473_ <= _e9405_);
                                                }
                                                let _e9483_ = phi_31286_;
                                                let _e9484_ = select(_e9405_, _e9473_, _e9483_);
                                                let _e9485_ = (_e9407_ != _e9407_);
                                                if _e9485_ {
                                                    phi_31301_ = true;
                                                } else {
                                                    phi_31301_ = (_e9475_ <= _e9407_);
                                                }
                                                let _e9488_ = phi_31301_;
                                                let _e9489_ = select(_e9407_, _e9475_, _e9488_);
                                                let _e9490_ = (_e9409_ != _e9409_);
                                                if _e9490_ {
                                                    phi_31316_ = true;
                                                } else {
                                                    phi_31316_ = (_e9477_ <= _e9409_);
                                                }
                                                let _e9493_ = phi_31316_;
                                                let _e9494_ = select(_e9409_, _e9477_, _e9493_);
                                                let _e9495_ = (_e9411_ != _e9411_);
                                                if _e9495_ {
                                                    phi_31331_ = true;
                                                } else {
                                                    phi_31331_ = (_e9479_ <= _e9411_);
                                                }
                                                let _e9498_ = phi_31331_;
                                                let _e9499_ = select(_e9411_, _e9479_, _e9498_);
                                                if _e9480_ {
                                                    phi_31346_ = true;
                                                } else {
                                                    phi_31346_ = (_e9473_ >= _e9405_);
                                                }
                                                let _e9502_ = phi_31346_;
                                                let _e9503_ = select(_e9405_, _e9473_, _e9502_);
                                                if _e9485_ {
                                                    phi_31361_ = true;
                                                } else {
                                                    phi_31361_ = (_e9475_ >= _e9407_);
                                                }
                                                let _e9506_ = phi_31361_;
                                                let _e9507_ = select(_e9407_, _e9475_, _e9506_);
                                                if _e9490_ {
                                                    phi_31376_ = true;
                                                } else {
                                                    phi_31376_ = (_e9477_ >= _e9409_);
                                                }
                                                let _e9510_ = phi_31376_;
                                                let _e9511_ = select(_e9409_, _e9477_, _e9510_);
                                                if _e9495_ {
                                                    phi_31391_ = true;
                                                } else {
                                                    phi_31391_ = (_e9479_ >= _e9411_);
                                                }
                                                let _e9514_ = phi_31391_;
                                                let _e9515_ = select(_e9411_, _e9479_, _e9514_);
                                                if (_e9484_ != _e9484_) {
                                                    phi_31406_ = true;
                                                } else {
                                                    phi_31406_ = (-1f >= _e9484_);
                                                }
                                                let _e9519_ = phi_31406_;
                                                let _e9520_ = select(_e9484_, -1f, _e9519_);
                                                if (_e9489_ != _e9489_) {
                                                    phi_31421_ = true;
                                                } else {
                                                    phi_31421_ = (-1f >= _e9489_);
                                                }
                                                let _e9524_ = phi_31421_;
                                                let _e9525_ = select(_e9489_, -1f, _e9524_);
                                                if (_e9494_ != _e9494_) {
                                                    phi_31436_ = true;
                                                } else {
                                                    phi_31436_ = (-1f >= _e9494_);
                                                }
                                                let _e9529_ = phi_31436_;
                                                let _e9530_ = select(_e9494_, -1f, _e9529_);
                                                if (_e9499_ != _e9499_) {
                                                    phi_31451_ = true;
                                                } else {
                                                    phi_31451_ = (-1f >= _e9499_);
                                                }
                                                let _e9534_ = phi_31451_;
                                                let _e9535_ = select(_e9499_, -1f, _e9534_);
                                                if (_e9520_ != _e9520_) {
                                                    phi_31466_ = true;
                                                } else {
                                                    phi_31466_ = (1f <= _e9520_);
                                                }
                                                let _e9539_ = phi_31466_;
                                                let _e9540_ = select(_e9520_, 1f, _e9539_);
                                                if (_e9525_ != _e9525_) {
                                                    phi_31481_ = true;
                                                } else {
                                                    phi_31481_ = (1f <= _e9525_);
                                                }
                                                let _e9544_ = phi_31481_;
                                                let _e9545_ = select(_e9525_, 1f, _e9544_);
                                                if (_e9530_ != _e9530_) {
                                                    phi_31496_ = true;
                                                } else {
                                                    phi_31496_ = (1f <= _e9530_);
                                                }
                                                let _e9549_ = phi_31496_;
                                                let _e9550_ = select(_e9530_, 1f, _e9549_);
                                                if (_e9535_ != _e9535_) {
                                                    phi_31511_ = true;
                                                } else {
                                                    phi_31511_ = (1f <= _e9535_);
                                                }
                                                let _e9554_ = phi_31511_;
                                                let _e9555_ = select(_e9535_, 1f, _e9554_);
                                                if (_e9503_ != _e9503_) {
                                                    phi_31526_ = true;
                                                } else {
                                                    phi_31526_ = (-1f >= _e9503_);
                                                }
                                                let _e9559_ = phi_31526_;
                                                let _e9560_ = select(_e9503_, -1f, _e9559_);
                                                if (_e9507_ != _e9507_) {
                                                    phi_31541_ = true;
                                                } else {
                                                    phi_31541_ = (-1f >= _e9507_);
                                                }
                                                let _e9564_ = phi_31541_;
                                                let _e9565_ = select(_e9507_, -1f, _e9564_);
                                                if (_e9511_ != _e9511_) {
                                                    phi_31556_ = true;
                                                } else {
                                                    phi_31556_ = (-1f >= _e9511_);
                                                }
                                                let _e9569_ = phi_31556_;
                                                let _e9570_ = select(_e9511_, -1f, _e9569_);
                                                if (_e9515_ != _e9515_) {
                                                    phi_31571_ = true;
                                                } else {
                                                    phi_31571_ = (-1f >= _e9515_);
                                                }
                                                let _e9574_ = phi_31571_;
                                                let _e9575_ = select(_e9515_, -1f, _e9574_);
                                                if (_e9560_ != _e9560_) {
                                                    phi_31586_ = true;
                                                } else {
                                                    phi_31586_ = (1f <= _e9560_);
                                                }
                                                let _e9579_ = phi_31586_;
                                                let _e9580_ = select(_e9560_, 1f, _e9579_);
                                                if (_e9565_ != _e9565_) {
                                                    phi_31601_ = true;
                                                } else {
                                                    phi_31601_ = (1f <= _e9565_);
                                                }
                                                let _e9584_ = phi_31601_;
                                                let _e9585_ = select(_e9565_, 1f, _e9584_);
                                                if (_e9570_ != _e9570_) {
                                                    phi_31616_ = true;
                                                } else {
                                                    phi_31616_ = (1f <= _e9570_);
                                                }
                                                let _e9589_ = phi_31616_;
                                                let _e9590_ = select(_e9570_, 1f, _e9589_);
                                                if (_e9575_ != _e9575_) {
                                                    phi_31631_ = true;
                                                } else {
                                                    phi_31631_ = (1f <= _e9575_);
                                                }
                                                let _e9594_ = phi_31631_;
                                                let _e9595_ = select(_e9575_, 1f, _e9594_);
                                                let _e9600_ = (0.5f * (_e9580_ + _e9540_));
                                                let _e9601_ = (0.5f * (_e9585_ + _e9545_));
                                                let _e9602_ = (0.5f * (_e9590_ + _e9550_));
                                                let _e9603_ = (0.5f * (_e9595_ + _e9555_));
                                                let _e9604_ = (_e9580_ - _e9540_);
                                                let _e9605_ = (_e9585_ - _e9545_);
                                                let _e9606_ = (_e9590_ - _e9550_);
                                                let _e9607_ = (_e9595_ - _e9555_);
                                                let _e9608_ = (0.5f * _e9604_);
                                                let _e9609_ = (0.5f * _e9605_);
                                                let _e9610_ = (0.5f * _e9606_);
                                                let _e9611_ = (0.5f * _e9607_);
                                                let _e9612_ = (_e9600_ * _e9600_);
                                                let _e9613_ = (_e9601_ * _e9601_);
                                                let _e9614_ = (_e9602_ * _e9602_);
                                                let _e9615_ = (_e9603_ * _e9603_);
                                                let _e9616_ = (_e9608_ * _e9608_);
                                                let _e9617_ = (_e9609_ * _e9609_);
                                                let _e9618_ = (_e9610_ * _e9610_);
                                                let _e9619_ = (_e9611_ * _e9611_);
                                                if (_e9604_ != _e9604_) {
                                                    phi_31646_ = true;
                                                } else {
                                                    phi_31646_ = (0f >= _e9604_);
                                                }
                                                let _e9623_ = phi_31646_;
                                                if (_e9605_ != _e9605_) {
                                                    phi_31661_ = true;
                                                } else {
                                                    phi_31661_ = (0f >= _e9605_);
                                                }
                                                let _e9628_ = phi_31661_;
                                                if (_e9606_ != _e9606_) {
                                                    phi_31676_ = true;
                                                } else {
                                                    phi_31676_ = (0f >= _e9606_);
                                                }
                                                let _e9633_ = phi_31676_;
                                                if (_e9607_ != _e9607_) {
                                                    phi_31691_ = true;
                                                } else {
                                                    phi_31691_ = (0f >= _e9607_);
                                                }
                                                let _e9638_ = phi_31691_;
                                                let _e9640_ = (_e9503_ - _e9484_);
                                                let _e9641_ = (_e9507_ - _e9489_);
                                                let _e9642_ = (_e9511_ - _e9494_);
                                                let _e9643_ = (_e9515_ - _e9499_);
                                                let _e9646_ = bitcast<f32>((bitcast<u32>(_e9405_) & 2147483647u));
                                                let _e9649_ = bitcast<f32>((bitcast<u32>(_e9407_) & 2147483647u));
                                                let _e9652_ = bitcast<f32>((bitcast<u32>(_e9409_) & 2147483647u));
                                                let _e9655_ = bitcast<f32>((bitcast<u32>(_e9411_) & 2147483647u));
                                                let _e9658_ = bitcast<f32>((bitcast<u32>(_e9473_) & 2147483647u));
                                                let _e9661_ = bitcast<f32>((bitcast<u32>(_e9475_) & 2147483647u));
                                                let _e9664_ = bitcast<f32>((bitcast<u32>(_e9477_) & 2147483647u));
                                                let _e9667_ = bitcast<f32>((bitcast<u32>(_e9479_) & 2147483647u));
                                                if (_e9646_ != _e9646_) {
                                                    phi_31706_ = true;
                                                } else {
                                                    phi_31706_ = (_e9658_ >= _e9646_);
                                                }
                                                let _e9671_ = phi_31706_;
                                                let _e9672_ = select(_e9646_, _e9658_, _e9671_);
                                                if (_e9649_ != _e9649_) {
                                                    phi_31721_ = true;
                                                } else {
                                                    phi_31721_ = (_e9661_ >= _e9649_);
                                                }
                                                let _e9676_ = phi_31721_;
                                                let _e9677_ = select(_e9649_, _e9661_, _e9676_);
                                                if (_e9652_ != _e9652_) {
                                                    phi_31736_ = true;
                                                } else {
                                                    phi_31736_ = (_e9664_ >= _e9652_);
                                                }
                                                let _e9681_ = phi_31736_;
                                                let _e9682_ = select(_e9652_, _e9664_, _e9681_);
                                                if (_e9655_ != _e9655_) {
                                                    phi_31751_ = true;
                                                } else {
                                                    phi_31751_ = (_e9667_ >= _e9655_);
                                                }
                                                let _e9686_ = phi_31751_;
                                                let _e9687_ = select(_e9655_, _e9667_, _e9686_);
                                                let _e9692_ = (1f - (_e9612_ + _e9616_));
                                                let _e9693_ = (1f - (_e9613_ + _e9617_));
                                                let _e9694_ = (1f - (_e9614_ + _e9618_));
                                                let _e9695_ = (1f - (_e9615_ + _e9619_));
                                                let _e9721_ = select(((_e9600_ * _e9692_) * ((_e9692_ * _e9692_) + ((4f * _e9612_) * _e9616_))), 0f, (_e9672_ <= 0f));
                                                let _e9723_ = select(((_e9601_ * _e9693_) * ((_e9693_ * _e9693_) + ((4f * _e9613_) * _e9617_))), 0f, (_e9677_ <= 0f));
                                                let _e9725_ = select(((_e9602_ * _e9694_) * ((_e9694_ * _e9694_) + ((4f * _e9614_) * _e9618_))), 0f, (_e9682_ <= 0f));
                                                let _e9727_ = select(((_e9603_ * _e9695_) * ((_e9695_ * _e9695_) + ((4f * _e9615_) * _e9619_))), 0f, (_e9687_ <= 0f));
                                                if (_e9672_ <= 1f) {
                                                    if (_e9677_ <= 1f) {
                                                        let _e9731_ = (_e9682_ <= 1f);
                                                        if _e9731_ {
                                                            phi_21371_ = (_e9687_ <= 1f);
                                                        } else {
                                                            phi_21371_ = bool();
                                                        }
                                                        let _e9734_ = phi_21371_;
                                                        phi_21373_ = _e9734_;
                                                        phi_21374_ = select(true, false, _e9731_);
                                                    } else {
                                                        phi_21373_ = bool();
                                                        phi_21374_ = true;
                                                    }
                                                    let _e9737_ = phi_21373_;
                                                    let _e9739_ = phi_21374_;
                                                    phi_21375_ = _e9737_;
                                                    phi_21376_ = _e9739_;
                                                } else {
                                                    phi_21375_ = bool();
                                                    phi_21376_ = true;
                                                }
                                                let _e9741_ = phi_21375_;
                                                let _e9743_ = phi_21376_;
                                                if select(_e9741_, false, _e9743_) {
                                                    phi_21613_ = type_32_(array<f32, 4>(_e9721_, _e9723_, _e9725_, _e9727_));
                                                } else {
                                                    if (_e9640_ != _e9640_) {
                                                        phi_31766_ = true;
                                                    } else {
                                                        phi_31766_ = (0.000001f >= _e9640_);
                                                    }
                                                    let _e9748_ = phi_31766_;
                                                    let _e9749_ = select(_e9640_, 0.000001f, _e9748_);
                                                    if (_e9641_ != _e9641_) {
                                                        phi_31781_ = true;
                                                    } else {
                                                        phi_31781_ = (0.000001f >= _e9641_);
                                                    }
                                                    let _e9753_ = phi_31781_;
                                                    let _e9754_ = select(_e9641_, 0.000001f, _e9753_);
                                                    if (_e9642_ != _e9642_) {
                                                        phi_31796_ = true;
                                                    } else {
                                                        phi_31796_ = (0.000001f >= _e9642_);
                                                    }
                                                    let _e9758_ = phi_31796_;
                                                    let _e9759_ = select(_e9642_, 0.000001f, _e9758_);
                                                    if (_e9643_ != _e9643_) {
                                                        phi_31811_ = true;
                                                    } else {
                                                        phi_31811_ = (0.000001f >= _e9643_);
                                                    }
                                                    let _e9763_ = phi_31811_;
                                                    let _e9764_ = select(_e9643_, 0.000001f, _e9763_);
                                                    let _e9767_ = bitcast<f32>((2129859011u - bitcast<u32>(_e9749_)));
                                                    let _e9770_ = bitcast<f32>((2129859011u - bitcast<u32>(_e9754_)));
                                                    let _e9773_ = bitcast<f32>((2129859011u - bitcast<u32>(_e9759_)));
                                                    let _e9776_ = bitcast<f32>((2129859011u - bitcast<u32>(_e9764_)));
                                                    let _e9786_ = (_e9767_ + (_e9767_ * (1f - (_e9749_ * _e9767_))));
                                                    let _e9788_ = (_e9770_ + (_e9770_ * (1f - (_e9754_ * _e9770_))));
                                                    let _e9790_ = (_e9773_ + (_e9773_ * (1f - (_e9759_ * _e9773_))));
                                                    let _e9792_ = (_e9776_ + (_e9776_ * (1f - (_e9764_ * _e9776_))));
                                                    phi_21613_ = type_32_(array<f32, 4>(select(select(select(_e9721_, ((select(_e9604_, 0f, _e9623_) * _e9721_) * (_e9786_ + (_e9786_ * (1f - (_e9749_ * _e9786_))))), (select((select(0f, 1f, (-1f <= _e9484_)) * select(0f, 1f, (_e9503_ <= 1f))), 1f, (_e9640_ <= 0.000001f)) <= 0f)), 0f, (1f <= _e9484_)), 0f, (_e9503_ <= -1f)), select(select(select(_e9723_, ((select(_e9605_, 0f, _e9628_) * _e9723_) * (_e9788_ + (_e9788_ * (1f - (_e9754_ * _e9788_))))), (select((select(0f, 1f, (-1f <= _e9489_)) * select(0f, 1f, (_e9507_ <= 1f))), 1f, (_e9641_ <= 0.000001f)) <= 0f)), 0f, (1f <= _e9489_)), 0f, (_e9507_ <= -1f)), select(select(select(_e9725_, ((select(_e9606_, 0f, _e9633_) * _e9725_) * (_e9790_ + (_e9790_ * (1f - (_e9759_ * _e9790_))))), (select((select(0f, 1f, (-1f <= _e9494_)) * select(0f, 1f, (_e9511_ <= 1f))), 1f, (_e9642_ <= 0.000001f)) <= 0f)), 0f, (1f <= _e9494_)), 0f, (_e9511_ <= -1f)), select(select(select(_e9727_, ((select(_e9607_, 0f, _e9638_) * _e9727_) * (_e9792_ + (_e9792_ * (1f - (_e9764_ * _e9792_))))), (select((select(0f, 1f, (-1f <= _e9499_)) * select(0f, 1f, (_e9515_ <= 1f))), 1f, (_e9643_ <= 0.000001f)) <= 0f)), 0f, (1f <= _e9499_)), 0f, (_e9515_ <= -1f))));
                                                }
                                                let _e9873_ = phi_21613_;
                                                phi_21649_ = type_33_(type_32_(array<f32, 4>(((_e9227_ * (1f - _e8517_)) + (_e8517_ * _e9873_.member[0])), ((_e9229_ * (1f - _e8522_)) + (_e8522_ * _e9873_.member[1])), ((_e9231_ * (1f - _e8527_)) + (_e8527_ * _e9873_.member[2])), ((_e9233_ * (1f - _e8532_)) + (_e8532_ * _e9873_.member[3])))), type_32_(_e9279_), type_32_(_e8661_));
                                            }
                                            let _e9908_ = phi_21649_;
                                            let _e9925_ = select(0f, _e479_.x, (bitcast<f32>((bitcast<u32>(_e479_.x) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e9927_ = select(0f, _e479_.y, (bitcast<f32>((bitcast<u32>(_e479_.y) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e9929_ = select(0f, _e479_.z, (bitcast<f32>((bitcast<u32>(_e479_.z) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e9931_ = select(0f, _e479_.w, (bitcast<f32>((bitcast<u32>(_e479_.w) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e9932_ = (_e9925_ != _e9925_);
                                            if _e9932_ {
                                                phi_31826_ = true;
                                            } else {
                                                phi_31826_ = (0f >= _e9925_);
                                            }
                                            let _e9935_ = phi_31826_;
                                            let _e9936_ = select(_e9925_, 0f, _e9935_);
                                            let _e9937_ = (_e9927_ != _e9927_);
                                            if _e9937_ {
                                                phi_31841_ = true;
                                            } else {
                                                phi_31841_ = (0f >= _e9927_);
                                            }
                                            let _e9940_ = phi_31841_;
                                            let _e9941_ = select(_e9927_, 0f, _e9940_);
                                            let _e9942_ = (_e9929_ != _e9929_);
                                            if _e9942_ {
                                                phi_31856_ = true;
                                            } else {
                                                phi_31856_ = (0f >= _e9929_);
                                            }
                                            let _e9945_ = phi_31856_;
                                            let _e9946_ = select(_e9929_, 0f, _e9945_);
                                            let _e9947_ = (_e9931_ != _e9931_);
                                            if _e9947_ {
                                                phi_31871_ = true;
                                            } else {
                                                phi_31871_ = (0f >= _e9931_);
                                            }
                                            let _e9950_ = phi_31871_;
                                            let _e9951_ = select(_e9931_, 0f, _e9950_);
                                            if (_e9936_ != _e9936_) {
                                                phi_31886_ = true;
                                            } else {
                                                phi_31886_ = (1000000000000f <= _e9936_);
                                            }
                                            let _e9955_ = phi_31886_;
                                            if (_e9941_ != _e9941_) {
                                                phi_31901_ = true;
                                            } else {
                                                phi_31901_ = (1000000000000f <= _e9941_);
                                            }
                                            let _e9960_ = phi_31901_;
                                            if (_e9946_ != _e9946_) {
                                                phi_31916_ = true;
                                            } else {
                                                phi_31916_ = (1000000000000f <= _e9946_);
                                            }
                                            let _e9965_ = phi_31916_;
                                            if (_e9951_ != _e9951_) {
                                                phi_31931_ = true;
                                            } else {
                                                phi_31931_ = (1000000000000f <= _e9951_);
                                            }
                                            let _e9970_ = phi_31931_;
                                            let _e9985_ = select(0f, _e486_.x, (bitcast<f32>((bitcast<u32>(_e486_.x) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e9987_ = select(0f, _e486_.y, (bitcast<f32>((bitcast<u32>(_e486_.y) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e9989_ = select(0f, _e486_.z, (bitcast<f32>((bitcast<u32>(_e486_.z) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e9991_ = select(0f, _e486_.w, (bitcast<f32>((bitcast<u32>(_e486_.w) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e9992_ = (_e9985_ != _e9985_);
                                            if _e9992_ {
                                                phi_31946_ = true;
                                            } else {
                                                phi_31946_ = (0f >= _e9985_);
                                            }
                                            let _e9995_ = phi_31946_;
                                            let _e9996_ = select(_e9985_, 0f, _e9995_);
                                            let _e9997_ = (_e9987_ != _e9987_);
                                            if _e9997_ {
                                                phi_31961_ = true;
                                            } else {
                                                phi_31961_ = (0f >= _e9987_);
                                            }
                                            let _e10000_ = phi_31961_;
                                            let _e10001_ = select(_e9987_, 0f, _e10000_);
                                            let _e10002_ = (_e9989_ != _e9989_);
                                            if _e10002_ {
                                                phi_31976_ = true;
                                            } else {
                                                phi_31976_ = (0f >= _e9989_);
                                            }
                                            let _e10005_ = phi_31976_;
                                            let _e10006_ = select(_e9989_, 0f, _e10005_);
                                            let _e10007_ = (_e9991_ != _e9991_);
                                            if _e10007_ {
                                                phi_31991_ = true;
                                            } else {
                                                phi_31991_ = (0f >= _e9991_);
                                            }
                                            let _e10010_ = phi_31991_;
                                            let _e10011_ = select(_e9991_, 0f, _e10010_);
                                            if (_e9996_ != _e9996_) {
                                                phi_32006_ = true;
                                            } else {
                                                phi_32006_ = (1000000000000f <= _e9996_);
                                            }
                                            let _e10015_ = phi_32006_;
                                            if (_e10001_ != _e10001_) {
                                                phi_32021_ = true;
                                            } else {
                                                phi_32021_ = (1000000000000f <= _e10001_);
                                            }
                                            let _e10020_ = phi_32021_;
                                            if (_e10006_ != _e10006_) {
                                                phi_32036_ = true;
                                            } else {
                                                phi_32036_ = (1000000000000f <= _e10006_);
                                            }
                                            let _e10025_ = phi_32036_;
                                            if (_e10011_ != _e10011_) {
                                                phi_32051_ = true;
                                            } else {
                                                phi_32051_ = (1000000000000f <= _e10011_);
                                            }
                                            let _e10030_ = phi_32051_;
                                            let _e10034_ = bitcast<u32>(_e6971_.member[0]);
                                            let _e10035_ = (_e10034_ & 2139095040u);
                                            if (_e10035_ == 2139095040u) {
                                                phi_21754_ = true;
                                            } else {
                                                phi_21754_ = (_e10035_ == 0u);
                                            }
                                            let _e10039_ = phi_21754_;
                                            let _e10044_ = bitcast<u32>(_e6971_.member[1]);
                                            let _e10045_ = (_e10044_ & 2139095040u);
                                            if (_e10045_ == 2139095040u) {
                                                phi_21771_ = true;
                                            } else {
                                                phi_21771_ = (_e10045_ == 0u);
                                            }
                                            let _e10049_ = phi_21771_;
                                            let _e10054_ = bitcast<u32>(_e6971_.member[2]);
                                            let _e10055_ = (_e10054_ & 2139095040u);
                                            if (_e10055_ == 2139095040u) {
                                                phi_21788_ = true;
                                            } else {
                                                phi_21788_ = (_e10055_ == 0u);
                                            }
                                            let _e10059_ = phi_21788_;
                                            let _e10064_ = bitcast<u32>(_e6971_.member[3]);
                                            let _e10065_ = (_e10064_ & 2139095040u);
                                            if (_e10065_ == 2139095040u) {
                                                phi_21805_ = true;
                                            } else {
                                                phi_21805_ = (_e10065_ == 0u);
                                            }
                                            let _e10069_ = phi_21805_;
                                            let _e10074_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e10034_, 0u, _e10039_))) & 2147483647u));
                                            let _e10077_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e10044_, 0u, _e10049_))) & 2147483647u));
                                            let _e10080_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e10054_, 0u, _e10059_))) & 2147483647u));
                                            let _e10083_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e10064_, 0u, _e10069_))) & 2147483647u));
                                            if (_e10074_ != _e10074_) {
                                                phi_32066_ = true;
                                            } else {
                                                phi_32066_ = (1000000f <= _e10074_);
                                            }
                                            let _e10087_ = phi_32066_;
                                            if (_e10077_ != _e10077_) {
                                                phi_32081_ = true;
                                            } else {
                                                phi_32081_ = (1000000f <= _e10077_);
                                            }
                                            let _e10092_ = phi_32081_;
                                            if (_e10080_ != _e10080_) {
                                                phi_32096_ = true;
                                            } else {
                                                phi_32096_ = (1000000f <= _e10080_);
                                            }
                                            let _e10097_ = phi_32096_;
                                            if (_e10083_ != _e10083_) {
                                                phi_32111_ = true;
                                            } else {
                                                phi_32111_ = (1000000f <= _e10083_);
                                            }
                                            let _e10102_ = phi_32111_;
                                            let _e10110_ = (((select(_e9936_, 1000000000000f, _e9955_) * select(_e10074_, 1000000f, _e10087_)) + (select(_e9941_, 1000000000000f, _e9960_) * select(_e10077_, 1000000f, _e10092_))) + ((select(_e9946_, 1000000000000f, _e9965_) * select(_e10080_, 1000000f, _e10097_)) + (select(_e9951_, 1000000000000f, _e9970_) * select(_e10083_, 1000000f, _e10102_))));
                                            let _e10111_ = (select(_e9996_, 1000000000000f, _e10015_) * _e10110_);
                                            let _e10112_ = (select(_e10001_, 1000000000000f, _e10020_) * _e10110_);
                                            let _e10113_ = (select(_e10006_, 1000000000000f, _e10025_) * _e10110_);
                                            let _e10114_ = (select(_e10011_, 1000000000000f, _e10030_) * _e10110_);
                                            if (_e10111_ != _e10111_) {
                                                phi_32126_ = true;
                                            } else {
                                                phi_32126_ = (1000000000000f <= _e10111_);
                                            }
                                            let _e10118_ = phi_32126_;
                                            let _e10119_ = select(_e10111_, 1000000000000f, _e10118_);
                                            if (_e10112_ != _e10112_) {
                                                phi_32141_ = true;
                                            } else {
                                                phi_32141_ = (1000000000000f <= _e10112_);
                                            }
                                            let _e10123_ = phi_32141_;
                                            let _e10124_ = select(_e10112_, 1000000000000f, _e10123_);
                                            if (_e10113_ != _e10113_) {
                                                phi_32156_ = true;
                                            } else {
                                                phi_32156_ = (1000000000000f <= _e10113_);
                                            }
                                            let _e10128_ = phi_32156_;
                                            let _e10129_ = select(_e10113_, 1000000000000f, _e10128_);
                                            if (_e10114_ != _e10114_) {
                                                phi_32171_ = true;
                                            } else {
                                                phi_32171_ = (1000000000000f <= _e10114_);
                                            }
                                            let _e10133_ = phi_32171_;
                                            let _e10134_ = select(_e10114_, 1000000000000f, _e10133_);
                                            let _e10135_ = (1f + _e10119_);
                                            let _e10136_ = (1f + _e10124_);
                                            let _e10137_ = (1f + _e10129_);
                                            let _e10138_ = (1f + _e10134_);
                                            let _e10141_ = bitcast<f32>((2129859011u - bitcast<u32>(_e10135_)));
                                            let _e10144_ = bitcast<f32>((2129859011u - bitcast<u32>(_e10136_)));
                                            let _e10147_ = bitcast<f32>((2129859011u - bitcast<u32>(_e10137_)));
                                            let _e10150_ = bitcast<f32>((2129859011u - bitcast<u32>(_e10138_)));
                                            let _e10160_ = (_e10141_ + (_e10141_ * (1f - (_e10135_ * _e10141_))));
                                            let _e10162_ = (_e10144_ + (_e10144_ * (1f - (_e10136_ * _e10144_))));
                                            let _e10164_ = (_e10147_ + (_e10147_ * (1f - (_e10137_ * _e10147_))));
                                            let _e10166_ = (_e10150_ + (_e10150_ * (1f - (_e10138_ * _e10150_))));
                                            let _e10176_ = (_e10160_ + (_e10160_ * (1f - (_e10135_ * _e10160_))));
                                            let _e10178_ = (_e10162_ + (_e10162_ * (1f - (_e10136_ * _e10162_))));
                                            let _e10180_ = (_e10164_ + (_e10164_ * (1f - (_e10137_ * _e10164_))));
                                            let _e10182_ = (_e10166_ + (_e10166_ * (1f - (_e10138_ * _e10166_))));
                                            if (_e10176_ != _e10176_) {
                                                phi_32186_ = true;
                                            } else {
                                                phi_32186_ = (0f >= _e10176_);
                                            }
                                            let _e10186_ = phi_32186_;
                                            let _e10187_ = select(_e10176_, 0f, _e10186_);
                                            if (_e10178_ != _e10178_) {
                                                phi_32201_ = true;
                                            } else {
                                                phi_32201_ = (0f >= _e10178_);
                                            }
                                            let _e10191_ = phi_32201_;
                                            let _e10192_ = select(_e10178_, 0f, _e10191_);
                                            if (_e10180_ != _e10180_) {
                                                phi_32216_ = true;
                                            } else {
                                                phi_32216_ = (0f >= _e10180_);
                                            }
                                            let _e10196_ = phi_32216_;
                                            let _e10197_ = select(_e10180_, 0f, _e10196_);
                                            if (_e10182_ != _e10182_) {
                                                phi_32231_ = true;
                                            } else {
                                                phi_32231_ = (0f >= _e10182_);
                                            }
                                            let _e10201_ = phi_32231_;
                                            let _e10202_ = select(_e10182_, 0f, _e10201_);
                                            if (_e10187_ != _e10187_) {
                                                phi_32246_ = true;
                                            } else {
                                                phi_32246_ = (1f <= _e10187_);
                                            }
                                            let _e10206_ = phi_32246_;
                                            if (_e10192_ != _e10192_) {
                                                phi_32261_ = true;
                                            } else {
                                                phi_32261_ = (1f <= _e10192_);
                                            }
                                            let _e10211_ = phi_32261_;
                                            if (_e10197_ != _e10197_) {
                                                phi_32276_ = true;
                                            } else {
                                                phi_32276_ = (1f <= _e10197_);
                                            }
                                            let _e10216_ = phi_32276_;
                                            if (_e10202_ != _e10202_) {
                                                phi_32291_ = true;
                                            } else {
                                                phi_32291_ = (1f <= _e10202_);
                                            }
                                            let _e10221_ = phi_32291_;
                                            let _e10224_ = select(select(_e10187_, 1f, _e10206_), 1f, (_e10119_ <= 0f));
                                            let _e10226_ = select(select(_e10192_, 1f, _e10211_), 1f, (_e10124_ <= 0f));
                                            let _e10228_ = select(select(_e10197_, 1f, _e10216_), 1f, (_e10129_ <= 0f));
                                            let _e10230_ = select(select(_e10202_, 1f, _e10221_), 1f, (_e10134_ <= 0f));
                                            if _e9932_ {
                                                phi_32306_ = true;
                                            } else {
                                                phi_32306_ = (0f >= _e9925_);
                                            }
                                            let _e10234_ = phi_32306_;
                                            let _e10235_ = select(_e9925_, 0f, _e10234_);
                                            if _e9937_ {
                                                phi_32321_ = true;
                                            } else {
                                                phi_32321_ = (0f >= _e9927_);
                                            }
                                            let _e10238_ = phi_32321_;
                                            let _e10239_ = select(_e9927_, 0f, _e10238_);
                                            if _e9942_ {
                                                phi_32336_ = true;
                                            } else {
                                                phi_32336_ = (0f >= _e9929_);
                                            }
                                            let _e10242_ = phi_32336_;
                                            let _e10243_ = select(_e9929_, 0f, _e10242_);
                                            if _e9947_ {
                                                phi_32351_ = true;
                                            } else {
                                                phi_32351_ = (0f >= _e9931_);
                                            }
                                            let _e10246_ = phi_32351_;
                                            let _e10247_ = select(_e9931_, 0f, _e10246_);
                                            if (_e10235_ != _e10235_) {
                                                phi_32366_ = true;
                                            } else {
                                                phi_32366_ = (1000000000000f <= _e10235_);
                                            }
                                            let _e10251_ = phi_32366_;
                                            if (_e10239_ != _e10239_) {
                                                phi_32381_ = true;
                                            } else {
                                                phi_32381_ = (1000000000000f <= _e10239_);
                                            }
                                            let _e10256_ = phi_32381_;
                                            if (_e10243_ != _e10243_) {
                                                phi_32396_ = true;
                                            } else {
                                                phi_32396_ = (1000000000000f <= _e10243_);
                                            }
                                            let _e10261_ = phi_32396_;
                                            if (_e10247_ != _e10247_) {
                                                phi_32411_ = true;
                                            } else {
                                                phi_32411_ = (1000000000000f <= _e10247_);
                                            }
                                            let _e10266_ = phi_32411_;
                                            if _e9992_ {
                                                phi_32426_ = true;
                                            } else {
                                                phi_32426_ = (0f >= _e9985_);
                                            }
                                            let _e10270_ = phi_32426_;
                                            let _e10271_ = select(_e9985_, 0f, _e10270_);
                                            if _e9997_ {
                                                phi_32441_ = true;
                                            } else {
                                                phi_32441_ = (0f >= _e9987_);
                                            }
                                            let _e10274_ = phi_32441_;
                                            let _e10275_ = select(_e9987_, 0f, _e10274_);
                                            if _e10002_ {
                                                phi_32456_ = true;
                                            } else {
                                                phi_32456_ = (0f >= _e9989_);
                                            }
                                            let _e10278_ = phi_32456_;
                                            let _e10279_ = select(_e9989_, 0f, _e10278_);
                                            if _e10007_ {
                                                phi_32471_ = true;
                                            } else {
                                                phi_32471_ = (0f >= _e9991_);
                                            }
                                            let _e10282_ = phi_32471_;
                                            let _e10283_ = select(_e9991_, 0f, _e10282_);
                                            if (_e10271_ != _e10271_) {
                                                phi_32486_ = true;
                                            } else {
                                                phi_32486_ = (1000000000000f <= _e10271_);
                                            }
                                            let _e10287_ = phi_32486_;
                                            if (_e10275_ != _e10275_) {
                                                phi_32501_ = true;
                                            } else {
                                                phi_32501_ = (1000000000000f <= _e10275_);
                                            }
                                            let _e10292_ = phi_32501_;
                                            if (_e10279_ != _e10279_) {
                                                phi_32516_ = true;
                                            } else {
                                                phi_32516_ = (1000000000000f <= _e10279_);
                                            }
                                            let _e10297_ = phi_32516_;
                                            if (_e10283_ != _e10283_) {
                                                phi_32531_ = true;
                                            } else {
                                                phi_32531_ = (1000000000000f <= _e10283_);
                                            }
                                            let _e10302_ = phi_32531_;
                                            let _e10306_ = bitcast<u32>(_e6969_.member[0]);
                                            let _e10307_ = (_e10306_ & 2139095040u);
                                            if (_e10307_ == 2139095040u) {
                                                phi_22024_ = true;
                                            } else {
                                                phi_22024_ = (_e10307_ == 0u);
                                            }
                                            let _e10311_ = phi_22024_;
                                            let _e10316_ = bitcast<u32>(_e6969_.member[1]);
                                            let _e10317_ = (_e10316_ & 2139095040u);
                                            if (_e10317_ == 2139095040u) {
                                                phi_22041_ = true;
                                            } else {
                                                phi_22041_ = (_e10317_ == 0u);
                                            }
                                            let _e10321_ = phi_22041_;
                                            let _e10326_ = bitcast<u32>(_e6969_.member[2]);
                                            let _e10327_ = (_e10326_ & 2139095040u);
                                            if (_e10327_ == 2139095040u) {
                                                phi_22058_ = true;
                                            } else {
                                                phi_22058_ = (_e10327_ == 0u);
                                            }
                                            let _e10331_ = phi_22058_;
                                            let _e10336_ = bitcast<u32>(_e6969_.member[3]);
                                            let _e10337_ = (_e10336_ & 2139095040u);
                                            if (_e10337_ == 2139095040u) {
                                                phi_22075_ = true;
                                            } else {
                                                phi_22075_ = (_e10337_ == 0u);
                                            }
                                            let _e10341_ = phi_22075_;
                                            let _e10346_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e10306_, 0u, _e10311_))) & 2147483647u));
                                            let _e10349_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e10316_, 0u, _e10321_))) & 2147483647u));
                                            let _e10352_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e10326_, 0u, _e10331_))) & 2147483647u));
                                            let _e10355_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e10336_, 0u, _e10341_))) & 2147483647u));
                                            if (_e10346_ != _e10346_) {
                                                phi_32546_ = true;
                                            } else {
                                                phi_32546_ = (1000000f <= _e10346_);
                                            }
                                            let _e10359_ = phi_32546_;
                                            if (_e10349_ != _e10349_) {
                                                phi_32561_ = true;
                                            } else {
                                                phi_32561_ = (1000000f <= _e10349_);
                                            }
                                            let _e10364_ = phi_32561_;
                                            if (_e10352_ != _e10352_) {
                                                phi_32576_ = true;
                                            } else {
                                                phi_32576_ = (1000000f <= _e10352_);
                                            }
                                            let _e10369_ = phi_32576_;
                                            if (_e10355_ != _e10355_) {
                                                phi_32591_ = true;
                                            } else {
                                                phi_32591_ = (1000000f <= _e10355_);
                                            }
                                            let _e10374_ = phi_32591_;
                                            let _e10382_ = (((select(_e10235_, 1000000000000f, _e10251_) * select(_e10346_, 1000000f, _e10359_)) + (select(_e10239_, 1000000000000f, _e10256_) * select(_e10349_, 1000000f, _e10364_))) + ((select(_e10243_, 1000000000000f, _e10261_) * select(_e10352_, 1000000f, _e10369_)) + (select(_e10247_, 1000000000000f, _e10266_) * select(_e10355_, 1000000f, _e10374_))));
                                            let _e10383_ = (select(_e10271_, 1000000000000f, _e10287_) * _e10382_);
                                            let _e10384_ = (select(_e10275_, 1000000000000f, _e10292_) * _e10382_);
                                            let _e10385_ = (select(_e10279_, 1000000000000f, _e10297_) * _e10382_);
                                            let _e10386_ = (select(_e10283_, 1000000000000f, _e10302_) * _e10382_);
                                            if (_e10383_ != _e10383_) {
                                                phi_32606_ = true;
                                            } else {
                                                phi_32606_ = (1000000000000f <= _e10383_);
                                            }
                                            let _e10390_ = phi_32606_;
                                            let _e10391_ = select(_e10383_, 1000000000000f, _e10390_);
                                            if (_e10384_ != _e10384_) {
                                                phi_32621_ = true;
                                            } else {
                                                phi_32621_ = (1000000000000f <= _e10384_);
                                            }
                                            let _e10395_ = phi_32621_;
                                            let _e10396_ = select(_e10384_, 1000000000000f, _e10395_);
                                            if (_e10385_ != _e10385_) {
                                                phi_32636_ = true;
                                            } else {
                                                phi_32636_ = (1000000000000f <= _e10385_);
                                            }
                                            let _e10400_ = phi_32636_;
                                            let _e10401_ = select(_e10385_, 1000000000000f, _e10400_);
                                            if (_e10386_ != _e10386_) {
                                                phi_32651_ = true;
                                            } else {
                                                phi_32651_ = (1000000000000f <= _e10386_);
                                            }
                                            let _e10405_ = phi_32651_;
                                            let _e10406_ = select(_e10386_, 1000000000000f, _e10405_);
                                            let _e10407_ = (1f + _e10391_);
                                            let _e10408_ = (1f + _e10396_);
                                            let _e10409_ = (1f + _e10401_);
                                            let _e10410_ = (1f + _e10406_);
                                            let _e10413_ = bitcast<f32>((2129859011u - bitcast<u32>(_e10407_)));
                                            let _e10416_ = bitcast<f32>((2129859011u - bitcast<u32>(_e10408_)));
                                            let _e10419_ = bitcast<f32>((2129859011u - bitcast<u32>(_e10409_)));
                                            let _e10422_ = bitcast<f32>((2129859011u - bitcast<u32>(_e10410_)));
                                            let _e10432_ = (_e10413_ + (_e10413_ * (1f - (_e10407_ * _e10413_))));
                                            let _e10434_ = (_e10416_ + (_e10416_ * (1f - (_e10408_ * _e10416_))));
                                            let _e10436_ = (_e10419_ + (_e10419_ * (1f - (_e10409_ * _e10419_))));
                                            let _e10438_ = (_e10422_ + (_e10422_ * (1f - (_e10410_ * _e10422_))));
                                            let _e10448_ = (_e10432_ + (_e10432_ * (1f - (_e10407_ * _e10432_))));
                                            let _e10450_ = (_e10434_ + (_e10434_ * (1f - (_e10408_ * _e10434_))));
                                            let _e10452_ = (_e10436_ + (_e10436_ * (1f - (_e10409_ * _e10436_))));
                                            let _e10454_ = (_e10438_ + (_e10438_ * (1f - (_e10410_ * _e10438_))));
                                            if (_e10448_ != _e10448_) {
                                                phi_32666_ = true;
                                            } else {
                                                phi_32666_ = (0f >= _e10448_);
                                            }
                                            let _e10458_ = phi_32666_;
                                            let _e10459_ = select(_e10448_, 0f, _e10458_);
                                            if (_e10450_ != _e10450_) {
                                                phi_32681_ = true;
                                            } else {
                                                phi_32681_ = (0f >= _e10450_);
                                            }
                                            let _e10463_ = phi_32681_;
                                            let _e10464_ = select(_e10450_, 0f, _e10463_);
                                            if (_e10452_ != _e10452_) {
                                                phi_32696_ = true;
                                            } else {
                                                phi_32696_ = (0f >= _e10452_);
                                            }
                                            let _e10468_ = phi_32696_;
                                            let _e10469_ = select(_e10452_, 0f, _e10468_);
                                            if (_e10454_ != _e10454_) {
                                                phi_32711_ = true;
                                            } else {
                                                phi_32711_ = (0f >= _e10454_);
                                            }
                                            let _e10473_ = phi_32711_;
                                            let _e10474_ = select(_e10454_, 0f, _e10473_);
                                            if (_e10459_ != _e10459_) {
                                                phi_32726_ = true;
                                            } else {
                                                phi_32726_ = (1f <= _e10459_);
                                            }
                                            let _e10478_ = phi_32726_;
                                            if (_e10464_ != _e10464_) {
                                                phi_32741_ = true;
                                            } else {
                                                phi_32741_ = (1f <= _e10464_);
                                            }
                                            let _e10483_ = phi_32741_;
                                            if (_e10469_ != _e10469_) {
                                                phi_32756_ = true;
                                            } else {
                                                phi_32756_ = (1f <= _e10469_);
                                            }
                                            let _e10488_ = phi_32756_;
                                            if (_e10474_ != _e10474_) {
                                                phi_32771_ = true;
                                            } else {
                                                phi_32771_ = (1f <= _e10474_);
                                            }
                                            let _e10493_ = phi_32771_;
                                            let _e10496_ = select(select(_e10459_, 1f, _e10478_), 1f, (_e10391_ <= 0f));
                                            let _e10498_ = select(select(_e10464_, 1f, _e10483_), 1f, (_e10396_ <= 0f));
                                            let _e10500_ = select(select(_e10469_, 1f, _e10488_), 1f, (_e10401_ <= 0f));
                                            let _e10502_ = select(select(_e10474_, 1f, _e10493_), 1f, (_e10406_ <= 0f));
                                            let _e10593_ = bitcast<u32>(((_e1006_ * _e10224_) * ((_e1061_ * _e8489_.member.member[0]) + (_e790_ * (_e6963_.member[0] * _e6967_.member[0])))));
                                            let _e10594_ = (_e10593_ & 2139095040u);
                                            if (_e10594_ == 2139095040u) {
                                                phi_22277_ = true;
                                            } else {
                                                phi_22277_ = (_e10594_ == 0u);
                                            }
                                            let _e10598_ = phi_22277_;
                                            let _e10601_ = bitcast<u32>(((_e1024_ * _e10226_) * ((_e1062_ * _e8489_.member.member[1]) + (_e808_ * (_e6963_.member[1] * _e6967_.member[1])))));
                                            let _e10602_ = (_e10601_ & 2139095040u);
                                            if (_e10602_ == 2139095040u) {
                                                phi_22293_ = true;
                                            } else {
                                                phi_22293_ = (_e10602_ == 0u);
                                            }
                                            let _e10606_ = phi_22293_;
                                            let _e10609_ = bitcast<u32>(((_e1042_ * _e10228_) * ((_e1063_ * _e8489_.member.member[2]) + (_e826_ * (_e6963_.member[2] * _e6967_.member[2])))));
                                            let _e10610_ = (_e10609_ & 2139095040u);
                                            if (_e10610_ == 2139095040u) {
                                                phi_22309_ = true;
                                            } else {
                                                phi_22309_ = (_e10610_ == 0u);
                                            }
                                            let _e10614_ = phi_22309_;
                                            let _e10617_ = bitcast<u32>(((_e1060_ * _e10230_) * ((_e1064_ * _e8489_.member.member[3]) + (_e844_ * (_e6963_.member[3] * _e6967_.member[3])))));
                                            let _e10618_ = (_e10617_ & 2139095040u);
                                            if (_e10618_ == 2139095040u) {
                                                phi_22325_ = true;
                                            } else {
                                                phi_22325_ = (_e10618_ == 0u);
                                            }
                                            let _e10622_ = phi_22325_;
                                            let _e10633_ = bitcast<u32>(((_e1006_ * _e10496_) * ((_e1061_ * _e9908_.member.member[0]) + (_e790_ * (_e6961_.member[0] * _e6965_.member[0])))));
                                            let _e10634_ = (_e10633_ & 2139095040u);
                                            if (_e10634_ == 2139095040u) {
                                                phi_22349_ = true;
                                            } else {
                                                phi_22349_ = (_e10634_ == 0u);
                                            }
                                            let _e10638_ = phi_22349_;
                                            let _e10641_ = bitcast<u32>(((_e1024_ * _e10498_) * ((_e1062_ * _e9908_.member.member[1]) + (_e808_ * (_e6961_.member[1] * _e6965_.member[1])))));
                                            let _e10642_ = (_e10641_ & 2139095040u);
                                            if (_e10642_ == 2139095040u) {
                                                phi_22365_ = true;
                                            } else {
                                                phi_22365_ = (_e10642_ == 0u);
                                            }
                                            let _e10646_ = phi_22365_;
                                            let _e10649_ = bitcast<u32>(((_e1042_ * _e10500_) * ((_e1063_ * _e9908_.member.member[2]) + (_e826_ * (_e6961_.member[2] * _e6965_.member[2])))));
                                            let _e10650_ = (_e10649_ & 2139095040u);
                                            if (_e10650_ == 2139095040u) {
                                                phi_22381_ = true;
                                            } else {
                                                phi_22381_ = (_e10650_ == 0u);
                                            }
                                            let _e10654_ = phi_22381_;
                                            let _e10657_ = bitcast<u32>(((_e1060_ * _e10502_) * ((_e1064_ * _e9908_.member.member[3]) + (_e844_ * (_e6961_.member[3] * _e6965_.member[3])))));
                                            let _e10658_ = (_e10657_ & 2139095040u);
                                            if (_e10658_ == 2139095040u) {
                                                phi_22397_ = true;
                                            } else {
                                                phi_22397_ = (_e10658_ == 0u);
                                            }
                                            let _e10662_ = phi_22397_;
                                            let _e10678_ = select(0f, _e790_, (bitcast<f32>((bitcast<u32>(_e790_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e10680_ = select(0f, _e808_, (bitcast<f32>((bitcast<u32>(_e808_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e10682_ = select(0f, _e826_, (bitcast<f32>((bitcast<u32>(_e826_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e10684_ = select(0f, _e844_, (bitcast<f32>((bitcast<u32>(_e844_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            if (_e10678_ != _e10678_) {
                                                phi_32786_ = true;
                                            } else {
                                                phi_32786_ = (0f >= _e10678_);
                                            }
                                            let _e10688_ = phi_32786_;
                                            let _e10689_ = select(_e10678_, 0f, _e10688_);
                                            if (_e10680_ != _e10680_) {
                                                phi_32801_ = true;
                                            } else {
                                                phi_32801_ = (0f >= _e10680_);
                                            }
                                            let _e10693_ = phi_32801_;
                                            let _e10694_ = select(_e10680_, 0f, _e10693_);
                                            if (_e10682_ != _e10682_) {
                                                phi_32816_ = true;
                                            } else {
                                                phi_32816_ = (0f >= _e10682_);
                                            }
                                            let _e10698_ = phi_32816_;
                                            let _e10699_ = select(_e10682_, 0f, _e10698_);
                                            if (_e10684_ != _e10684_) {
                                                phi_32831_ = true;
                                            } else {
                                                phi_32831_ = (0f >= _e10684_);
                                            }
                                            let _e10703_ = phi_32831_;
                                            let _e10704_ = select(_e10684_, 0f, _e10703_);
                                            if (_e10689_ != _e10689_) {
                                                phi_32846_ = true;
                                            } else {
                                                phi_32846_ = (1f <= _e10689_);
                                            }
                                            let _e10708_ = phi_32846_;
                                            if (_e10694_ != _e10694_) {
                                                phi_32861_ = true;
                                            } else {
                                                phi_32861_ = (1f <= _e10694_);
                                            }
                                            let _e10713_ = phi_32861_;
                                            if (_e10699_ != _e10699_) {
                                                phi_32876_ = true;
                                            } else {
                                                phi_32876_ = (1f <= _e10699_);
                                            }
                                            let _e10718_ = phi_32876_;
                                            if (_e10704_ != _e10704_) {
                                                phi_32891_ = true;
                                            } else {
                                                phi_32891_ = (1f <= _e10704_);
                                            }
                                            let _e10723_ = phi_32891_;
                                            let _e10738_ = select(0f, _e934_, (bitcast<f32>((bitcast<u32>(_e934_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e10740_ = select(0f, _e952_, (bitcast<f32>((bitcast<u32>(_e952_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e10742_ = select(0f, _e970_, (bitcast<f32>((bitcast<u32>(_e970_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e10744_ = select(0f, _e988_, (bitcast<f32>((bitcast<u32>(_e988_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            if (_e10738_ != _e10738_) {
                                                phi_32906_ = true;
                                            } else {
                                                phi_32906_ = (-4f >= _e10738_);
                                            }
                                            let _e10748_ = phi_32906_;
                                            let _e10749_ = select(_e10738_, -4f, _e10748_);
                                            if (_e10740_ != _e10740_) {
                                                phi_32921_ = true;
                                            } else {
                                                phi_32921_ = (-4f >= _e10740_);
                                            }
                                            let _e10753_ = phi_32921_;
                                            let _e10754_ = select(_e10740_, -4f, _e10753_);
                                            if (_e10742_ != _e10742_) {
                                                phi_32936_ = true;
                                            } else {
                                                phi_32936_ = (-4f >= _e10742_);
                                            }
                                            let _e10758_ = phi_32936_;
                                            let _e10759_ = select(_e10742_, -4f, _e10758_);
                                            if (_e10744_ != _e10744_) {
                                                phi_32951_ = true;
                                            } else {
                                                phi_32951_ = (-4f >= _e10744_);
                                            }
                                            let _e10763_ = phi_32951_;
                                            let _e10764_ = select(_e10744_, -4f, _e10763_);
                                            if (_e10749_ != _e10749_) {
                                                phi_32966_ = true;
                                            } else {
                                                phi_32966_ = (4f <= _e10749_);
                                            }
                                            let _e10768_ = phi_32966_;
                                            let _e10769_ = select(_e10749_, 4f, _e10768_);
                                            if (_e10754_ != _e10754_) {
                                                phi_32981_ = true;
                                            } else {
                                                phi_32981_ = (4f <= _e10754_);
                                            }
                                            let _e10773_ = phi_32981_;
                                            let _e10774_ = select(_e10754_, 4f, _e10773_);
                                            if (_e10759_ != _e10759_) {
                                                phi_32996_ = true;
                                            } else {
                                                phi_32996_ = (4f <= _e10759_);
                                            }
                                            let _e10778_ = phi_32996_;
                                            let _e10779_ = select(_e10759_, 4f, _e10778_);
                                            if (_e10764_ != _e10764_) {
                                                phi_33011_ = true;
                                            } else {
                                                phi_33011_ = (4f <= _e10764_);
                                            }
                                            let _e10783_ = phi_33011_;
                                            let _e10784_ = select(_e10764_, 4f, _e10783_);
                                            let _e10798_ = select(0f, _e1006_, (bitcast<f32>((bitcast<u32>(_e1006_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e10800_ = select(0f, _e1024_, (bitcast<f32>((bitcast<u32>(_e1024_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e10802_ = select(0f, _e1042_, (bitcast<f32>((bitcast<u32>(_e1042_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            let _e10804_ = select(0f, _e1060_, (bitcast<f32>((bitcast<u32>(_e1060_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                            if (_e10798_ != _e10798_) {
                                                phi_33026_ = true;
                                            } else {
                                                phi_33026_ = (-4f >= _e10798_);
                                            }
                                            let _e10808_ = phi_33026_;
                                            let _e10809_ = select(_e10798_, -4f, _e10808_);
                                            if (_e10800_ != _e10800_) {
                                                phi_33041_ = true;
                                            } else {
                                                phi_33041_ = (-4f >= _e10800_);
                                            }
                                            let _e10813_ = phi_33041_;
                                            let _e10814_ = select(_e10800_, -4f, _e10813_);
                                            if (_e10802_ != _e10802_) {
                                                phi_33056_ = true;
                                            } else {
                                                phi_33056_ = (-4f >= _e10802_);
                                            }
                                            let _e10818_ = phi_33056_;
                                            let _e10819_ = select(_e10802_, -4f, _e10818_);
                                            if (_e10804_ != _e10804_) {
                                                phi_33071_ = true;
                                            } else {
                                                phi_33071_ = (-4f >= _e10804_);
                                            }
                                            let _e10823_ = phi_33071_;
                                            let _e10824_ = select(_e10804_, -4f, _e10823_);
                                            if (_e10809_ != _e10809_) {
                                                phi_33086_ = true;
                                            } else {
                                                phi_33086_ = (4f <= _e10809_);
                                            }
                                            let _e10828_ = phi_33086_;
                                            if (_e10814_ != _e10814_) {
                                                phi_33101_ = true;
                                            } else {
                                                phi_33101_ = (4f <= _e10814_);
                                            }
                                            let _e10833_ = phi_33101_;
                                            if (_e10819_ != _e10819_) {
                                                phi_33116_ = true;
                                            } else {
                                                phi_33116_ = (4f <= _e10819_);
                                            }
                                            let _e10838_ = phi_33116_;
                                            if (_e10824_ != _e10824_) {
                                                phi_33131_ = true;
                                            } else {
                                                phi_33131_ = (4f <= _e10824_);
                                            }
                                            let _e10843_ = phi_33131_;
                                            let _e10845_ = (_e10224_ * _e8489_.member.member[0]);
                                            let _e10846_ = (_e10226_ * _e8489_.member.member[1]);
                                            let _e10847_ = (_e10228_ * _e8489_.member.member[2]);
                                            let _e10848_ = (_e10230_ * _e8489_.member.member[3]);
                                            let _e10849_ = (_e10496_ * _e9908_.member.member[0]);
                                            let _e10850_ = (_e10498_ * _e9908_.member.member[1]);
                                            let _e10851_ = (_e10500_ * _e9908_.member.member[2]);
                                            let _e10852_ = (_e10502_ * _e9908_.member.member[3]);
                                            let _e10907_ = (select(_e10809_, 4f, _e10828_) * (1f - select(_e10689_, 1f, _e10708_)));
                                            let _e10908_ = (select(_e10814_, 4f, _e10833_) * (1f - select(_e10694_, 1f, _e10713_)));
                                            let _e10909_ = (select(_e10819_, 4f, _e10838_) * (1f - select(_e10699_, 1f, _e10718_)));
                                            let _e10910_ = (select(_e10824_, 4f, _e10843_) * (1f - select(_e10704_, 1f, _e10723_)));
                                            let _e10919_ = bitcast<u32>((_e10907_ * ((_e10224_ * _e8489_.member_1_.member[0]) + (_e10769_ * (_e10845_ * _e10846_)))));
                                            let _e10920_ = (_e10919_ & 2139095040u);
                                            if (_e10920_ == 2139095040u) {
                                                phi_22854_ = true;
                                            } else {
                                                phi_22854_ = (_e10920_ == 0u);
                                            }
                                            let _e10924_ = phi_22854_;
                                            let _e10927_ = bitcast<u32>((_e10908_ * ((_e10226_ * _e8489_.member_1_.member[1]) + (_e10774_ * (_e10846_ * _e10847_)))));
                                            let _e10928_ = (_e10927_ & 2139095040u);
                                            if (_e10928_ == 2139095040u) {
                                                phi_22871_ = true;
                                            } else {
                                                phi_22871_ = (_e10928_ == 0u);
                                            }
                                            let _e10932_ = phi_22871_;
                                            let _e10935_ = bitcast<u32>((_e10909_ * ((_e10228_ * _e8489_.member_1_.member[2]) + (_e10779_ * (_e10847_ * _e10848_)))));
                                            let _e10936_ = (_e10935_ & 2139095040u);
                                            if (_e10936_ == 2139095040u) {
                                                phi_22888_ = true;
                                            } else {
                                                phi_22888_ = (_e10936_ == 0u);
                                            }
                                            let _e10940_ = phi_22888_;
                                            let _e10943_ = bitcast<u32>((_e10910_ * ((_e10230_ * _e8489_.member_1_.member[3]) + (_e10784_ * (_e10848_ * _e10845_)))));
                                            let _e10944_ = (_e10943_ & 2139095040u);
                                            if (_e10944_ == 2139095040u) {
                                                phi_22905_ = true;
                                            } else {
                                                phi_22905_ = (_e10944_ == 0u);
                                            }
                                            let _e10948_ = phi_22905_;
                                            let _e10951_ = bitcast<u32>((_e10907_ * ((_e10496_ * _e9908_.member_1_.member[0]) + (_e10769_ * (_e10849_ * _e10850_)))));
                                            let _e10952_ = (_e10951_ & 2139095040u);
                                            if (_e10952_ == 2139095040u) {
                                                phi_22925_ = true;
                                            } else {
                                                phi_22925_ = (_e10952_ == 0u);
                                            }
                                            let _e10956_ = phi_22925_;
                                            let _e10959_ = bitcast<u32>((_e10908_ * ((_e10498_ * _e9908_.member_1_.member[1]) + (_e10774_ * (_e10850_ * _e10851_)))));
                                            let _e10960_ = (_e10959_ & 2139095040u);
                                            if (_e10960_ == 2139095040u) {
                                                phi_22942_ = true;
                                            } else {
                                                phi_22942_ = (_e10960_ == 0u);
                                            }
                                            let _e10964_ = phi_22942_;
                                            let _e10967_ = bitcast<u32>((_e10909_ * ((_e10500_ * _e9908_.member_1_.member[2]) + (_e10779_ * (_e10851_ * _e10852_)))));
                                            let _e10968_ = (_e10967_ & 2139095040u);
                                            if (_e10968_ == 2139095040u) {
                                                phi_22959_ = true;
                                            } else {
                                                phi_22959_ = (_e10968_ == 0u);
                                            }
                                            let _e10972_ = phi_22959_;
                                            let _e10975_ = bitcast<u32>((_e10910_ * ((_e10502_ * _e9908_.member_1_.member[3]) + (_e10784_ * (_e10852_ * _e10849_)))));
                                            let _e10976_ = (_e10975_ & 2139095040u);
                                            if (_e10976_ == 2139095040u) {
                                                phi_22976_ = true;
                                            } else {
                                                phi_22976_ = (_e10976_ == 0u);
                                            }
                                            let _e10980_ = phi_22976_;
                                            let _e10983_ = (_e2361_ * 6u);
                                            let _e10988_ = bitcast<u32>(_e6971_.member[0]);
                                            let _e10989_ = (_e10988_ & 2139095040u);
                                            if (_e10989_ == 2139095040u) {
                                                phi_23009_ = true;
                                            } else {
                                                phi_23009_ = (_e10989_ == 0u);
                                            }
                                            let _e10993_ = phi_23009_;
                                            let _e10996_ = bitcast<u32>(_e6971_.member[1]);
                                            let _e10997_ = (_e10996_ & 2139095040u);
                                            if (_e10997_ == 2139095040u) {
                                                phi_23025_ = true;
                                            } else {
                                                phi_23025_ = (_e10997_ == 0u);
                                            }
                                            let _e11001_ = phi_23025_;
                                            let _e11004_ = bitcast<u32>(_e6971_.member[2]);
                                            let _e11005_ = (_e11004_ & 2139095040u);
                                            if (_e11005_ == 2139095040u) {
                                                phi_23041_ = true;
                                            } else {
                                                phi_23041_ = (_e11005_ == 0u);
                                            }
                                            let _e11009_ = phi_23041_;
                                            let _e11012_ = bitcast<u32>(_e6971_.member[3]);
                                            let _e11013_ = (_e11012_ & 2139095040u);
                                            if (_e11013_ == 2139095040u) {
                                                phi_23057_ = true;
                                            } else {
                                                phi_23057_ = (_e11013_ == 0u);
                                            }
                                            let _e11017_ = phi_23057_;
                                            let _e11021_ = (_e10983_ < _e195_);
                                            if _e11021_ {
                                                if _e11021_ {
                                                } else {
                                                    phi_35748_ = true;
                                                    break;
                                                }
                                                feature_outputs.member[_e10983_] = vec4<f32>(bitcast<f32>(select(_e10988_, 0u, _e10993_)), bitcast<f32>(select(_e10996_, 0u, _e11001_)), bitcast<f32>(select(_e11004_, 0u, _e11009_)), bitcast<f32>(select(_e11012_, 0u, _e11017_)));
                                            }
                                            let _e11024_ = (_e10983_ + 1u);
                                            let _e11029_ = bitcast<u32>(_e6969_.member[0]);
                                            let _e11030_ = (_e11029_ & 2139095040u);
                                            if (_e11030_ == 2139095040u) {
                                                phi_23090_ = true;
                                            } else {
                                                phi_23090_ = (_e11030_ == 0u);
                                            }
                                            let _e11034_ = phi_23090_;
                                            let _e11037_ = bitcast<u32>(_e6969_.member[1]);
                                            let _e11038_ = (_e11037_ & 2139095040u);
                                            if (_e11038_ == 2139095040u) {
                                                phi_23106_ = true;
                                            } else {
                                                phi_23106_ = (_e11038_ == 0u);
                                            }
                                            let _e11042_ = phi_23106_;
                                            let _e11045_ = bitcast<u32>(_e6969_.member[2]);
                                            let _e11046_ = (_e11045_ & 2139095040u);
                                            if (_e11046_ == 2139095040u) {
                                                phi_23122_ = true;
                                            } else {
                                                phi_23122_ = (_e11046_ == 0u);
                                            }
                                            let _e11050_ = phi_23122_;
                                            let _e11053_ = bitcast<u32>(_e6969_.member[3]);
                                            let _e11054_ = (_e11053_ & 2139095040u);
                                            if (_e11054_ == 2139095040u) {
                                                phi_23138_ = true;
                                            } else {
                                                phi_23138_ = (_e11054_ == 0u);
                                            }
                                            let _e11058_ = phi_23138_;
                                            let _e11062_ = (_e11024_ < _e195_);
                                            if _e11062_ {
                                                if _e11062_ {
                                                } else {
                                                    phi_35748_ = true;
                                                    break;
                                                }
                                                feature_outputs.member[_e11024_] = vec4<f32>(bitcast<f32>(select(_e11029_, 0u, _e11034_)), bitcast<f32>(select(_e11037_, 0u, _e11042_)), bitcast<f32>(select(_e11045_, 0u, _e11050_)), bitcast<f32>(select(_e11053_, 0u, _e11058_)));
                                            }
                                            let _e11065_ = (_e10983_ + 2u);
                                            let _e11066_ = bitcast<u32>(bitcast<f32>(select(_e10593_, 0u, _e10598_)));
                                            let _e11067_ = (_e11066_ & 2139095040u);
                                            if (_e11067_ == 2139095040u) {
                                                phi_23166_ = true;
                                            } else {
                                                phi_23166_ = (_e11067_ == 0u);
                                            }
                                            let _e11071_ = phi_23166_;
                                            let _e11074_ = bitcast<u32>(bitcast<f32>(select(_e10601_, 0u, _e10606_)));
                                            let _e11075_ = (_e11074_ & 2139095040u);
                                            if (_e11075_ == 2139095040u) {
                                                phi_23182_ = true;
                                            } else {
                                                phi_23182_ = (_e11075_ == 0u);
                                            }
                                            let _e11079_ = phi_23182_;
                                            let _e11082_ = bitcast<u32>(bitcast<f32>(select(_e10609_, 0u, _e10614_)));
                                            let _e11083_ = (_e11082_ & 2139095040u);
                                            if (_e11083_ == 2139095040u) {
                                                phi_23198_ = true;
                                            } else {
                                                phi_23198_ = (_e11083_ == 0u);
                                            }
                                            let _e11087_ = phi_23198_;
                                            let _e11090_ = bitcast<u32>(bitcast<f32>(select(_e10617_, 0u, _e10622_)));
                                            let _e11091_ = (_e11090_ & 2139095040u);
                                            if (_e11091_ == 2139095040u) {
                                                phi_23214_ = true;
                                            } else {
                                                phi_23214_ = (_e11091_ == 0u);
                                            }
                                            let _e11095_ = phi_23214_;
                                            let _e11099_ = (_e11065_ < _e195_);
                                            if _e11099_ {
                                                if _e11099_ {
                                                } else {
                                                    phi_35748_ = true;
                                                    break;
                                                }
                                                feature_outputs.member[_e11065_] = vec4<f32>(bitcast<f32>(select(_e11066_, 0u, _e11071_)), bitcast<f32>(select(_e11074_, 0u, _e11079_)), bitcast<f32>(select(_e11082_, 0u, _e11087_)), bitcast<f32>(select(_e11090_, 0u, _e11095_)));
                                            }
                                            let _e11102_ = (_e10983_ + 3u);
                                            let _e11103_ = bitcast<u32>(bitcast<f32>(select(_e10633_, 0u, _e10638_)));
                                            let _e11104_ = (_e11103_ & 2139095040u);
                                            if (_e11104_ == 2139095040u) {
                                                phi_23242_ = true;
                                            } else {
                                                phi_23242_ = (_e11104_ == 0u);
                                            }
                                            let _e11108_ = phi_23242_;
                                            let _e11111_ = bitcast<u32>(bitcast<f32>(select(_e10641_, 0u, _e10646_)));
                                            let _e11112_ = (_e11111_ & 2139095040u);
                                            if (_e11112_ == 2139095040u) {
                                                phi_23258_ = true;
                                            } else {
                                                phi_23258_ = (_e11112_ == 0u);
                                            }
                                            let _e11116_ = phi_23258_;
                                            let _e11119_ = bitcast<u32>(bitcast<f32>(select(_e10649_, 0u, _e10654_)));
                                            let _e11120_ = (_e11119_ & 2139095040u);
                                            if (_e11120_ == 2139095040u) {
                                                phi_23274_ = true;
                                            } else {
                                                phi_23274_ = (_e11120_ == 0u);
                                            }
                                            let _e11124_ = phi_23274_;
                                            let _e11127_ = bitcast<u32>(bitcast<f32>(select(_e10657_, 0u, _e10662_)));
                                            let _e11128_ = (_e11127_ & 2139095040u);
                                            if (_e11128_ == 2139095040u) {
                                                phi_23290_ = true;
                                            } else {
                                                phi_23290_ = (_e11128_ == 0u);
                                            }
                                            let _e11132_ = phi_23290_;
                                            let _e11136_ = (_e11102_ < _e195_);
                                            if _e11136_ {
                                                if _e11136_ {
                                                } else {
                                                    phi_35748_ = true;
                                                    break;
                                                }
                                                feature_outputs.member[_e11102_] = vec4<f32>(bitcast<f32>(select(_e11103_, 0u, _e11108_)), bitcast<f32>(select(_e11111_, 0u, _e11116_)), bitcast<f32>(select(_e11119_, 0u, _e11124_)), bitcast<f32>(select(_e11127_, 0u, _e11132_)));
                                            }
                                            let _e11139_ = (_e10983_ + 4u);
                                            let _e11140_ = bitcast<u32>(bitcast<f32>(select(_e10919_, 0u, _e10924_)));
                                            let _e11141_ = (_e11140_ & 2139095040u);
                                            if (_e11141_ == 2139095040u) {
                                                phi_23322_ = true;
                                            } else {
                                                phi_23322_ = (_e11141_ == 0u);
                                            }
                                            let _e11145_ = phi_23322_;
                                            let _e11148_ = bitcast<u32>(bitcast<f32>(select(_e10927_, 0u, _e10932_)));
                                            let _e11149_ = (_e11148_ & 2139095040u);
                                            if (_e11149_ == 2139095040u) {
                                                phi_23338_ = true;
                                            } else {
                                                phi_23338_ = (_e11149_ == 0u);
                                            }
                                            let _e11153_ = phi_23338_;
                                            let _e11156_ = bitcast<u32>(bitcast<f32>(select(_e10935_, 0u, _e10940_)));
                                            let _e11157_ = (_e11156_ & 2139095040u);
                                            if (_e11157_ == 2139095040u) {
                                                phi_23354_ = true;
                                            } else {
                                                phi_23354_ = (_e11157_ == 0u);
                                            }
                                            let _e11161_ = phi_23354_;
                                            let _e11164_ = bitcast<u32>(bitcast<f32>(select(_e10943_, 0u, _e10948_)));
                                            let _e11165_ = (_e11164_ & 2139095040u);
                                            if (_e11165_ == 2139095040u) {
                                                phi_23370_ = true;
                                            } else {
                                                phi_23370_ = (_e11165_ == 0u);
                                            }
                                            let _e11169_ = phi_23370_;
                                            let _e11173_ = (_e11139_ < _e195_);
                                            if _e11173_ {
                                                if _e11173_ {
                                                } else {
                                                    phi_35748_ = true;
                                                    break;
                                                }
                                                feature_outputs.member[_e11139_] = vec4<f32>(bitcast<f32>(select(_e11140_, 0u, _e11145_)), bitcast<f32>(select(_e11148_, 0u, _e11153_)), bitcast<f32>(select(_e11156_, 0u, _e11161_)), bitcast<f32>(select(_e11164_, 0u, _e11169_)));
                                            }
                                            let _e11176_ = (_e10983_ + 5u);
                                            let _e11177_ = bitcast<u32>(bitcast<f32>(select(_e10951_, 0u, _e10956_)));
                                            let _e11178_ = (_e11177_ & 2139095040u);
                                            if (_e11178_ == 2139095040u) {
                                                phi_23402_ = true;
                                            } else {
                                                phi_23402_ = (_e11178_ == 0u);
                                            }
                                            let _e11182_ = phi_23402_;
                                            let _e11185_ = bitcast<u32>(bitcast<f32>(select(_e10959_, 0u, _e10964_)));
                                            let _e11186_ = (_e11185_ & 2139095040u);
                                            if (_e11186_ == 2139095040u) {
                                                phi_23418_ = true;
                                            } else {
                                                phi_23418_ = (_e11186_ == 0u);
                                            }
                                            let _e11190_ = phi_23418_;
                                            let _e11193_ = bitcast<u32>(bitcast<f32>(select(_e10967_, 0u, _e10972_)));
                                            let _e11194_ = (_e11193_ & 2139095040u);
                                            if (_e11194_ == 2139095040u) {
                                                phi_23434_ = true;
                                            } else {
                                                phi_23434_ = (_e11194_ == 0u);
                                            }
                                            let _e11198_ = phi_23434_;
                                            let _e11201_ = bitcast<u32>(bitcast<f32>(select(_e10975_, 0u, _e10980_)));
                                            let _e11202_ = (_e11201_ & 2139095040u);
                                            if (_e11202_ == 2139095040u) {
                                                phi_23450_ = true;
                                            } else {
                                                phi_23450_ = (_e11202_ == 0u);
                                            }
                                            let _e11206_ = phi_23450_;
                                            let _e11210_ = (_e11176_ < _e195_);
                                            if _e11210_ {
                                                if _e11210_ {
                                                } else {
                                                    phi_35748_ = true;
                                                    break;
                                                }
                                                feature_outputs.member[_e11176_] = vec4<f32>(bitcast<f32>(select(_e11177_, 0u, _e11182_)), bitcast<f32>(select(_e11185_, 0u, _e11190_)), bitcast<f32>(select(_e11193_, 0u, _e11198_)), bitcast<f32>(select(_e11201_, 0u, _e11206_)));
                                            }
                                            if ((_e197_ + 1u) == _e2356_) {
                                                local_21_ = array<f32, 4>(_e8489_.member_2_.member[0], _e8489_.member_2_.member[1], _e8489_.member_2_.member[2], _e8489_.member_2_.member[3]);
                                                local_22_ = array<f32, 4>(_e9908_.member_2_.member[0], _e9908_.member_2_.member[1], _e9908_.member_2_.member[2], _e9908_.member_2_.member[3]);
                                                phi_23484_ = type_15_(0u, 4u);
                                                loop {
                                                    let _e11226_ = phi_23484_;
                                                    if (_e11226_.member < _e11226_.member_1_) {
                                                        phi_23485_ = type_15_((_e11226_.member + 1u), _e11226_.member_1_);
                                                        phi_23508_ = type_15_(1u, _e11226_.member);
                                                    } else {
                                                        phi_23485_ = _e11226_;
                                                        phi_23508_ = type_15_(0u, u32());
                                                    }
                                                    let _e11239_ = phi_23485_;
                                                    let _e11241_ = phi_23508_;
                                                    let _e11245_ = (bitcast<i32>(_e11241_.member) != 0i);
                                                    if _e11245_ {
                                                        let _e11246_ = (_e11241_.member_1_ < 4u);
                                                        if _e11246_ {
                                                        } else {
                                                            phi_34825_ = true;
                                                            break;
                                                        }
                                                        let _e11248_ = local_21_[_e11241_.member_1_];
                                                        let _e11249_ = (24u + _e11241_.member_1_);
                                                        if (_e11249_ < 256u) {
                                                        } else {
                                                            phi_34825_ = true;
                                                            break;
                                                        }
                                                        aux_scratch[_e11249_] = _e11248_;
                                                        if _e11246_ {
                                                        } else {
                                                            phi_34825_ = true;
                                                            break;
                                                        }
                                                        let _e11253_ = local_22_[_e11241_.member_1_];
                                                        let _e11254_ = (28u + _e11241_.member_1_);
                                                        if (_e11254_ < 256u) {
                                                        } else {
                                                            phi_34825_ = true;
                                                            break;
                                                        }
                                                        aux_scratch[_e11254_] = _e11253_;
                                                    }
                                                    phi_23484_ = _e11239_;
                                                    phi_34825_ = _e7048_;
                                                    if !(_e11245_) {
                                                        break;
                                                    }
                                                }
                                                let _e11259_ = phi_34825_;
                                                phi_35748_ = _e11259_;
                                                if _e11259_ {
                                                    break;
                                                }
                                                phi_35753_ = _e11259_;
                                            } else {
                                                phi_35753_ = _e7048_;
                                            }
                                            let _e11261_ = phi_35753_;
                                            phi_35752_ = _e11261_;
                                        } else {
                                            phi_35752_ = _e6955_;
                                        }
                                        let _e11263_ = phi_35752_;
                                        phi_35751_ = _e11263_;
                                    } else {
                                        phi_35751_ = _e6955_;
                                    }
                                    let _e11265_ = phi_35751_;
                                    workgroupBarrier();
                                    phi_35750_ = _e11265_;
                                } else {
                                    phi_35750_ = _e2327_;
                                }
                                let _e11267_ = phi_35750_;
                                phi_35749_ = _e11267_;
                            } else {
                                phi_35749_ = _e2327_;
                            }
                            let _e11269_ = phi_35749_;
                            phi_33582_ = _e11269_;
                            phi_5322_ = _e2342_;
                            phi_35748_ = _e11269_;
                            if !(_e2348_) {
                                break;
                            }
                        }
                        let _e11272_ = phi_35748_;
                        phi_35754_ = _e11272_;
                        if _e11272_ {
                            break;
                        }
                        phi_35755_ = _e11272_;
                    } else {
                        phi_35755_ = _e1756_;
                    }
                    let _e11274_ = phi_35755_;
                    phi_33585_ = _e11274_;
                    phi_3985_ = _e1771_;
                    phi_35754_ = _e11274_;
                    if !(_e1777_) {
                        break;
                    }
                }
                let _e11277_ = phi_35754_;
                if _e11277_ {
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
