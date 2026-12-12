struct type_6_ {
    member: array<vec4<f32>>,
}

struct type_13_ {
    member: u32,
    member_1_: u32,
    member_2_: u32,
    member_3_: u32,
    member_4_: u32,
    member_5_: u32,
    member_6_: u32,
    member_7_: u32,
}

struct type_14_ {
    member: type_13_,
}

struct type_16_ {
    member: f32,
    member_1_: f32,
    member_2_: f32,
    member_3_: f32,
    member_4_: f32,
    member_5_: f32,
}

struct type_20_ {
    member: vec4<f32>,
    member_1_: vec4<f32>,
}

var<private> wg_id_1_: vec3<u32>;
var<private> local_id_1_: vec3<u32>;
@group(0) @binding(0) 
var<uniform> uniforms: type_14_;
@group(0) @binding(1) 
var<storage> inputs: type_6_;
@group(0) @binding(4) 
var<storage, read_write> tile_checkpoints: type_6_;
@group(0) @binding(2) 
var<storage> mod_inputs: type_6_;
@group(0) @binding(3) 
var<storage> stage_params: type_6_;
var<workgroup> scan_scratch: array<f32, 1024>;
@group(0) @binding(5) 
var<storage, read_write> outputs: type_6_;
@group(0) @binding(6) 
var<storage, read_write> aux_outputs: type_6_;

fn function_() {
    var phi_180_: vec4<f32>;
    var phi_193_: vec4<f32>;
    var phi_206_: vec4<f32>;
    var phi_219_: vec4<f32>;
    var phi_232_: vec4<f32>;
    var phi_245_: vec4<f32>;
    var phi_258_: vec4<f32>;
    var phi_271_: vec4<f32>;
    var phi_284_: vec4<f32>;
    var phi_297_: vec4<f32>;
    var phi_310_: vec4<f32>;
    var phi_323_: vec4<f32>;
    var phi_336_: vec4<f32>;
    var phi_350_: vec4<f32>;
    var phi_363_: vec4<f32>;
    var phi_404_: vec4<f32>;
    var phi_417_: vec4<f32>;
    var phi_430_: vec4<f32>;
    var phi_443_: vec4<f32>;
    var phi_9142_: bool;
    var phi_445_: vec4<f32>;
    var phi_448_: vec4<f32>;
    var phi_450_: vec4<f32>;
    var phi_452_: vec4<f32>;
    var phi_454_: u32;
    var phi_475_: u32;
    var phi_497_: bool;
    var phi_514_: bool;
    var phi_531_: bool;
    var phi_548_: bool;
    var phi_577_: bool;
    var phi_594_: bool;
    var phi_611_: bool;
    var phi_628_: bool;
    var phi_682_: bool;
    var phi_699_: bool;
    var phi_716_: bool;
    var phi_733_: bool;
    var phi_762_: bool;
    var phi_779_: bool;
    var phi_796_: bool;
    var phi_813_: bool;
    var phi_2591_: vec4<f32>;
    var phi_2603_: bool;
    var phi_2620_: bool;
    var phi_2637_: bool;
    var phi_2654_: bool;
    var phi_2676_: vec4<f32>;
    var phi_2688_: bool;
    var phi_2705_: bool;
    var phi_2722_: bool;
    var phi_2739_: bool;
    var phi_2746_: vec4<f32>;
    var phi_2299_: vec4<f32>;
    var phi_2312_: bool;
    var phi_2405_: bool;
    var phi_2445_: bool;
    var phi_2461_: bool;
    var phi_2477_: bool;
    var phi_2493_: bool;
    var phi_2522_: bool;
    var phi_2538_: bool;
    var phi_2554_: bool;
    var phi_2570_: bool;
    var phi_2339_: bool;
    var phi_2355_: bool;
    var phi_2371_: bool;
    var phi_2387_: bool;
    var phi_2578_: type_20_;
    var phi_2748_: type_20_;
    var phi_2750_: type_20_;
    var phi_2799_: vec4<f32>;
    var phi_2812_: vec4<f32>;
    var phi_2825_: vec4<f32>;
    var phi_2838_: vec4<f32>;
    var phi_2774_: vec4<f32>;
    var phi_2787_: vec4<f32>;
    var phi_2839_: vec4<f32>;
    var phi_2840_: vec4<f32>;
    var phi_2841_: vec4<f32>;
    var phi_2842_: vec4<f32>;
    var phi_2843_: vec4<f32>;
    var phi_2844_: vec4<f32>;
    var phi_2845_: vec4<f32>;
    var phi_2846_: vec4<f32>;
    var phi_2848_: vec4<f32>;
    var phi_2849_: vec4<f32>;
    var phi_2850_: vec4<f32>;
    var phi_2851_: vec4<f32>;
    var phi_2852_: bool;
    var phi_9097_: bool;
    var phi_2861_: vec4<f32>;
    var phi_2864_: vec4<f32>;
    var phi_2866_: vec4<f32>;
    var phi_2868_: vec4<f32>;
    var phi_2870_: vec4<f32>;
    var phi_2872_: vec4<f32>;
    var phi_2874_: vec4<f32>;
    var phi_2876_: vec4<f32>;
    var phi_2878_: vec4<f32>;
    var phi_2880_: vec4<f32>;
    var phi_2882_: u32;
    var phi_2900_: f32;
    var phi_3017_: bool;
    var phi_3023_: f32;
    var phi_3024_: f32;
    var phi_2965_: f32;
    var phi_2966_: f32;
    var phi_3025_: f32;
    var phi_3036_: f32;
    var phi_3153_: bool;
    var phi_3159_: f32;
    var phi_3160_: f32;
    var phi_3101_: f32;
    var phi_3102_: f32;
    var phi_3161_: f32;
    var phi_3172_: f32;
    var phi_3290_: bool;
    var phi_3296_: f32;
    var phi_3297_: f32;
    var phi_3238_: f32;
    var phi_3239_: f32;
    var phi_3298_: f32;
    var phi_3309_: f32;
    var phi_3427_: bool;
    var phi_3433_: f32;
    var phi_3434_: f32;
    var phi_3375_: f32;
    var phi_3376_: f32;
    var phi_3435_: f32;
    var phi_3446_: f32;
    var phi_3563_: bool;
    var phi_3569_: f32;
    var phi_3570_: f32;
    var phi_3511_: f32;
    var phi_3512_: f32;
    var phi_3571_: f32;
    var phi_3585_: f32;
    var phi_3596_: bool;
    var phi_3602_: f32;
    var phi_3619_: f32;
    var phi_3630_: bool;
    var phi_3636_: f32;
    var phi_3637_: f32;
    var phi_3655_: bool;
    var phi_3657_: bool;
    var phi_3658_: bool;
    var phi_3676_: f32;
    var phi_3687_: f32;
    var phi_3805_: bool;
    var phi_3811_: f32;
    var phi_3812_: f32;
    var phi_3753_: f32;
    var phi_3754_: f32;
    var phi_3813_: f32;
    var phi_3931_: bool;
    var phi_3937_: f32;
    var phi_3938_: f32;
    var phi_3879_: f32;
    var phi_3880_: f32;
    var phi_3939_: f32;
    var phi_4098_: bool;
    var phi_4104_: f32;
    var phi_4105_: f32;
    var phi_4046_: f32;
    var phi_4047_: f32;
    var phi_4106_: f32;
    var phi_4234_: bool;
    var phi_4240_: f32;
    var phi_4241_: f32;
    var phi_4182_: f32;
    var phi_4183_: f32;
    var phi_4242_: f32;
    var phi_4272_: type_16_;
    var phi_4283_: f32;
    var phi_4294_: f32;
    var phi_4440_: type_16_;
    var phi_4441_: type_16_;
    var phi_4547_: type_16_;
    var phi_4549_: u32;
    var phi_4552_: type_16_;
    var phi_4652_: type_16_;
    var phi_4654_: type_16_;
    var phi_4655_: bool;
    var phi_4659_: type_16_;
    var phi_4712_: type_16_;
    var phi_4550_: u32;
    var phi_4553_: type_16_;
    var phi_9027_: bool;
    var phi_4776_: array<f32, 2>;
    var phi_4799_: array<f32, 2>;
    var phi_4809_: u32;
    var phi_4810_: u32;
    var phi_4853_: bool;
    var phi_4870_: bool;
    var phi_4891_: vec4<f32>;
    var phi_4902_: vec4<f32>;
    var phi_4931_: bool;
    var phi_4947_: vec4<f32>;
    var phi_4958_: bool;
    var phi_4974_: vec4<f32>;
    var phi_4985_: bool;
    var phi_5001_: vec4<f32>;
    var phi_5002_: vec4<f32>;
    var phi_5003_: vec4<f32>;
    var phi_5004_: vec4<f32>;
    var phi_5018_: f32;
    var phi_5029_: f32;
    var phi_5147_: bool;
    var phi_5153_: f32;
    var phi_5154_: f32;
    var phi_5095_: f32;
    var phi_5096_: f32;
    var phi_5155_: f32;
    var phi_5273_: bool;
    var phi_5279_: f32;
    var phi_5280_: f32;
    var phi_5221_: f32;
    var phi_5222_: f32;
    var phi_5281_: f32;
    var phi_5440_: bool;
    var phi_5446_: f32;
    var phi_5447_: f32;
    var phi_5388_: f32;
    var phi_5389_: f32;
    var phi_5448_: f32;
    var phi_5576_: bool;
    var phi_5582_: f32;
    var phi_5583_: f32;
    var phi_5524_: f32;
    var phi_5525_: f32;
    var phi_5584_: f32;
    var phi_5614_: type_16_;
    var phi_5625_: f32;
    var phi_5636_: f32;
    var phi_5782_: type_16_;
    var phi_5783_: type_16_;
    var phi_5889_: type_16_;
    var phi_5891_: u32;
    var phi_5894_: type_16_;
    var phi_5994_: type_16_;
    var phi_5996_: type_16_;
    var phi_5997_: bool;
    var phi_6001_: type_16_;
    var phi_6054_: type_16_;
    var phi_5892_: u32;
    var phi_5895_: type_16_;
    var phi_9347_: bool;
    var phi_6118_: array<f32, 2>;
    var phi_6141_: array<f32, 2>;
    var phi_6151_: u32;
    var phi_6152_: u32;
    var phi_6195_: bool;
    var phi_6212_: bool;
    var phi_6233_: vec4<f32>;
    var phi_6244_: vec4<f32>;
    var phi_6273_: bool;
    var phi_6289_: vec4<f32>;
    var phi_6300_: bool;
    var phi_6316_: vec4<f32>;
    var phi_6327_: bool;
    var phi_6343_: vec4<f32>;
    var phi_6344_: vec4<f32>;
    var phi_6345_: vec4<f32>;
    var phi_6346_: vec4<f32>;
    var phi_9473_: bool;
    var phi_6347_: vec4<f32>;
    var phi_6348_: vec4<f32>;
    var phi_6349_: vec4<f32>;
    var phi_6350_: vec4<f32>;
    var phi_6351_: vec4<f32>;
    var phi_9472_: bool;
    var phi_6352_: vec4<f32>;
    var phi_6353_: vec4<f32>;
    var phi_6354_: vec4<f32>;
    var phi_6355_: vec4<f32>;
    var phi_6356_: vec4<f32>;
    var phi_6357_: vec4<f32>;
    var phi_6358_: vec4<f32>;
    var phi_6359_: vec4<f32>;
    var phi_6360_: vec4<f32>;
    var phi_6361_: vec4<f32>;
    var phi_9471_: bool;
    var phi_6362_: vec4<f32>;
    var phi_6363_: vec4<f32>;
    var phi_6364_: vec4<f32>;
    var phi_6365_: vec4<f32>;
    var phi_6366_: vec4<f32>;
    var phi_6367_: vec4<f32>;
    var phi_6368_: vec4<f32>;
    var phi_6369_: vec4<f32>;
    var phi_6370_: vec4<f32>;
    var phi_6371_: vec4<f32>;
    var phi_6372_: bool;
    var phi_6765_: f32;
    var phi_6776_: f32;
    var phi_6788_: f32;
    var phi_6799_: f32;
    var phi_6812_: f32;
    var phi_6817_: f32;
    var phi_6822_: f32;
    var phi_6827_: f32;
    var phi_6852_: f32;
    var phi_6853_: f32;
    var phi_6854_: f32;
    var phi_6855_: f32;
    var phi_6856_: f32;
    var phi_6857_: f32;
    var phi_6858_: f32;
    var phi_6859_: f32;
    var phi_6888_: f32;
    var phi_6891_: f32;
    var phi_6893_: f32;
    var phi_6895_: f32;
    var phi_6897_: u32;
    var phi_6899_: f32;
    var phi_6901_: f32;
    var phi_6903_: f32;
    var phi_6905_: f32;
    var phi_6966_: f32;
    var phi_6967_: f32;
    var phi_6968_: f32;
    var phi_6969_: f32;
    var phi_6889_: f32;
    var phi_6892_: f32;
    var phi_6894_: f32;
    var phi_6896_: f32;
    var phi_6898_: u32;
    var phi_6900_: f32;
    var phi_6902_: f32;
    var phi_6904_: f32;
    var phi_6906_: f32;
    var phi_9457_: bool;
    var phi_7049_: array<f32, 2>;
    var phi_7050_: array<f32, 2>;
    var phi_7060_: u32;
    var phi_7078_: bool;
    var phi_7102_: bool;
    var phi_7127_: bool;
    var phi_7151_: bool;
    var phi_7158_: array<f32, 2>;
    var phi_7159_: array<f32, 2>;
    var phi_7171_: vec4<f32>;
    var phi_7183_: vec4<f32>;
    var phi_7195_: vec4<f32>;
    var phi_7207_: vec4<f32>;
    var phi_7236_: bool;
    var phi_7252_: vec4<f32>;
    var phi_7263_: bool;
    var phi_7279_: vec4<f32>;
    var phi_7290_: bool;
    var phi_7306_: vec4<f32>;
    var phi_7332_: bool;
    var phi_7348_: vec4<f32>;
    var phi_7359_: bool;
    var phi_7375_: vec4<f32>;
    var phi_7386_: bool;
    var phi_7402_: vec4<f32>;
    var phi_7403_: vec4<f32>;
    var phi_7404_: vec4<f32>;
    var phi_7405_: vec4<f32>;
    var phi_7406_: vec4<f32>;
    var phi_7407_: vec4<f32>;
    var phi_7408_: vec4<f32>;
    var phi_6405_: f32;
    var phi_6416_: f32;
    var phi_6429_: f32;
    var phi_6434_: f32;
    var phi_6451_: f32;
    var phi_6452_: f32;
    var phi_6453_: f32;
    var phi_6454_: f32;
    var phi_6469_: f32;
    var phi_6472_: f32;
    var phi_6474_: f32;
    var phi_6476_: f32;
    var phi_6478_: u32;
    var phi_6480_: f32;
    var phi_6482_: f32;
    var phi_6519_: f32;
    var phi_6520_: f32;
    var phi_6470_: f32;
    var phi_6473_: f32;
    var phi_6475_: f32;
    var phi_6477_: f32;
    var phi_6479_: u32;
    var phi_6481_: f32;
    var phi_6483_: f32;
    var phi_9497_: bool;
    var phi_6569_: array<f32, 2>;
    var phi_6579_: u32;
    var phi_6597_: bool;
    var phi_6621_: bool;
    var phi_6628_: array<f32, 2>;
    var phi_6640_: vec4<f32>;
    var phi_6652_: vec4<f32>;
    var phi_6681_: bool;
    var phi_6697_: vec4<f32>;
    var phi_6708_: bool;
    var phi_6724_: vec4<f32>;
    var phi_6735_: bool;
    var phi_6751_: vec4<f32>;
    var phi_6752_: vec4<f32>;
    var phi_6753_: vec4<f32>;
    var phi_6754_: vec4<f32>;
    var phi_9510_: bool;
    var phi_7409_: vec4<f32>;
    var phi_7410_: vec4<f32>;
    var phi_7411_: vec4<f32>;
    var phi_7412_: vec4<f32>;
    var phi_7413_: vec4<f32>;
    var phi_7414_: vec4<f32>;
    var phi_7415_: vec4<f32>;
    var phi_7416_: vec4<f32>;
    var phi_7417_: vec4<f32>;
    var phi_7418_: vec4<f32>;
    var phi_9509_: bool;
    var phi_7419_: vec4<f32>;
    var phi_7420_: vec4<f32>;
    var phi_7421_: vec4<f32>;
    var phi_7422_: vec4<f32>;
    var phi_7423_: vec4<f32>;
    var phi_7424_: vec4<f32>;
    var phi_7425_: vec4<f32>;
    var phi_7426_: vec4<f32>;
    var phi_7427_: vec4<f32>;
    var phi_7428_: vec4<f32>;
    var phi_9508_: bool;
    var phi_2862_: vec4<f32>;
    var phi_2865_: vec4<f32>;
    var phi_2867_: vec4<f32>;
    var phi_2869_: vec4<f32>;
    var phi_2871_: vec4<f32>;
    var phi_2873_: vec4<f32>;
    var phi_2875_: vec4<f32>;
    var phi_2877_: vec4<f32>;
    var phi_2879_: vec4<f32>;
    var phi_2881_: vec4<f32>;
    var phi_2883_: u32;
    var phi_9507_: bool;
    var local: vec4<f32>;
    var local_1_: vec4<f32>;
    var local_2_: vec4<f32>;
    var local_3_: vec4<f32>;
    var local_4_: vec4<f32>;
    var local_5_: vec4<f32>;
    var local_6_: vec4<f32>;
    var local_7_: vec4<f32>;
    var phi_7560_: bool;
    var phi_7576_: bool;
    var phi_7592_: bool;
    var phi_7608_: bool;
    var local_8_: vec4<f32>;
    var local_9_: vec4<f32>;
    var local_10_: vec4<f32>;
    var local_11_: vec4<f32>;
    var local_12_: vec4<f32>;
    var local_13_: vec4<f32>;
    var local_14_: vec4<f32>;
    var local_15_: vec4<f32>;
    var phi_7855_: bool;
    var phi_7871_: bool;
    var phi_7887_: bool;
    var phi_7903_: bool;
    var phi_7919_: bool;
    var phi_7935_: bool;
    var phi_7951_: bool;
    var phi_7967_: bool;
    var phi_8027_: bool;
    var phi_8043_: bool;
    var phi_8059_: bool;
    var phi_8075_: bool;
    var phi_8092_: bool;
    var phi_8108_: bool;
    var phi_8124_: bool;
    var phi_8140_: bool;
    var phi_8200_: bool;
    var phi_8216_: bool;
    var phi_8232_: bool;
    var phi_8248_: bool;
    var phi_8371_: bool;
    var phi_8377_: f32;
    var phi_8378_: f32;
    var phi_8319_: f32;
    var phi_8320_: f32;
    var phi_8379_: f32;
    var phi_8415_: bool;
    var phi_8431_: bool;
    var phi_8447_: bool;
    var phi_8463_: bool;
    var phi_8492_: bool;
    var phi_8508_: bool;
    var phi_8524_: bool;
    var phi_8540_: bool;
    var phi_8548_: type_20_;
    var phi_7628_: bool;
    var phi_7644_: bool;
    var phi_7660_: bool;
    var phi_7676_: bool;
    var phi_7736_: bool;
    var phi_7752_: bool;
    var phi_7768_: bool;
    var phi_7784_: bool;
    var local_16_: vec4<f32>;
    var local_17_: vec4<f32>;
    var local_18_: vec4<f32>;
    var local_19_: vec4<f32>;
    var local_20_: vec4<f32>;
    var local_21_: vec4<f32>;
    var local_22_: vec4<f32>;
    var local_23_: vec4<f32>;
    var local_24_: vec4<f32>;
    var local_25_: vec4<f32>;
    var local_26_: vec4<f32>;
    var local_27_: vec4<f32>;
    var phi_850_: vec4<f32>;
    var phi_851_: vec4<f32>;
    var phi_867_: bool;
    var phi_873_: f32;
    var phi_890_: bool;
    var phi_896_: f32;
    var phi_897_: f32;
    var phi_9588_: bool;
    var phi_904_: vec4<f32>;
    var phi_907_: vec4<f32>;
    var phi_909_: vec4<f32>;
    var phi_911_: vec4<f32>;
    var phi_913_: vec4<f32>;
    var phi_915_: vec4<f32>;
    var phi_917_: vec4<f32>;
    var phi_919_: vec4<f32>;
    var phi_921_: f32;
    var phi_923_: f32;
    var phi_925_: u32;
    var phi_943_: f32;
    var phi_1060_: bool;
    var phi_1066_: f32;
    var phi_1067_: f32;
    var phi_1008_: f32;
    var phi_1009_: f32;
    var phi_1068_: f32;
    var phi_1079_: f32;
    var phi_1196_: bool;
    var phi_1202_: f32;
    var phi_1203_: f32;
    var phi_1144_: f32;
    var phi_1145_: f32;
    var phi_1204_: f32;
    var phi_1583_: f32;
    var phi_1594_: f32;
    var phi_1606_: f32;
    var phi_1617_: f32;
    var phi_1630_: f32;
    var phi_1635_: f32;
    var phi_1640_: f32;
    var phi_1645_: f32;
    var phi_1670_: f32;
    var phi_1671_: f32;
    var phi_1672_: f32;
    var phi_1673_: f32;
    var phi_1674_: f32;
    var phi_1675_: f32;
    var phi_1676_: f32;
    var phi_1677_: f32;
    var phi_1706_: f32;
    var phi_1709_: f32;
    var phi_1711_: f32;
    var phi_1713_: f32;
    var phi_1715_: u32;
    var phi_1717_: f32;
    var phi_1719_: f32;
    var phi_1721_: f32;
    var phi_1723_: f32;
    var phi_1784_: f32;
    var phi_1785_: f32;
    var phi_1786_: f32;
    var phi_1787_: f32;
    var phi_1707_: f32;
    var phi_1710_: f32;
    var phi_1712_: f32;
    var phi_1714_: f32;
    var phi_1716_: u32;
    var phi_1718_: f32;
    var phi_1720_: f32;
    var phi_1722_: f32;
    var phi_1724_: f32;
    var phi_9564_: bool;
    var phi_1867_: array<f32, 2>;
    var phi_1868_: array<f32, 2>;
    var phi_1878_: u32;
    var phi_1896_: bool;
    var phi_1920_: bool;
    var phi_1945_: bool;
    var phi_1969_: bool;
    var phi_1976_: array<f32, 2>;
    var phi_1977_: array<f32, 2>;
    var phi_1989_: vec4<f32>;
    var phi_2001_: vec4<f32>;
    var phi_2013_: vec4<f32>;
    var phi_2025_: vec4<f32>;
    var phi_2051_: bool;
    var phi_2067_: vec4<f32>;
    var phi_2078_: bool;
    var phi_2094_: vec4<f32>;
    var phi_2107_: bool;
    var phi_2135_: bool;
    var phi_2151_: vec4<f32>;
    var phi_2162_: bool;
    var phi_2178_: vec4<f32>;
    var phi_2191_: bool;
    var phi_2197_: vec4<f32>;
    var phi_2198_: vec4<f32>;
    var phi_2199_: vec4<f32>;
    var phi_2200_: vec4<f32>;
    var phi_2201_: f32;
    var phi_2202_: f32;
    var phi_1235_: f32;
    var phi_1246_: f32;
    var phi_1259_: f32;
    var phi_1264_: f32;
    var phi_1281_: f32;
    var phi_1282_: f32;
    var phi_1283_: f32;
    var phi_1284_: f32;
    var phi_1299_: f32;
    var phi_1302_: f32;
    var phi_1304_: f32;
    var phi_1306_: f32;
    var phi_1308_: u32;
    var phi_1310_: f32;
    var phi_1312_: f32;
    var phi_1349_: f32;
    var phi_1350_: f32;
    var phi_1300_: f32;
    var phi_1303_: f32;
    var phi_1305_: f32;
    var phi_1307_: f32;
    var phi_1309_: u32;
    var phi_1311_: f32;
    var phi_1313_: f32;
    var phi_9625_: bool;
    var phi_1399_: array<f32, 2>;
    var phi_1409_: u32;
    var phi_1427_: bool;
    var phi_1451_: bool;
    var phi_1458_: array<f32, 2>;
    var phi_1470_: vec4<f32>;
    var phi_1482_: vec4<f32>;
    var phi_1508_: bool;
    var phi_1524_: vec4<f32>;
    var phi_1535_: bool;
    var phi_1551_: vec4<f32>;
    var phi_1564_: bool;
    var phi_1570_: vec4<f32>;
    var phi_1571_: vec4<f32>;
    var phi_1572_: f32;
    var phi_9637_: bool;
    var phi_2203_: vec4<f32>;
    var phi_2204_: vec4<f32>;
    var phi_2205_: vec4<f32>;
    var phi_2206_: vec4<f32>;
    var phi_2207_: vec4<f32>;
    var phi_2208_: vec4<f32>;
    var phi_2209_: vec4<f32>;
    var phi_2210_: vec4<f32>;
    var phi_2211_: f32;
    var phi_2212_: f32;
    var phi_9636_: bool;
    var phi_905_: vec4<f32>;
    var phi_908_: vec4<f32>;
    var phi_910_: vec4<f32>;
    var phi_912_: vec4<f32>;
    var phi_914_: vec4<f32>;
    var phi_916_: vec4<f32>;
    var phi_918_: vec4<f32>;
    var phi_920_: vec4<f32>;
    var phi_922_: f32;
    var phi_924_: f32;
    var phi_926_: u32;
    var phi_9635_: bool;
    var local_28_: vec4<f32>;
    var local_29_: vec4<f32>;
    var local_30_: vec4<f32>;
    var local_31_: vec4<f32>;
    var local_32_: f32;
    var local_33_: f32;
    var phi_9690_: bool;
    var phi_8644_: vec4<f32>;
    var phi_8645_: vec4<f32>;
    var phi_8646_: vec4<f32>;
    var phi_8647_: vec4<f32>;
    var phi_9689_: bool;
    var phi_446_: vec4<f32>;
    var phi_449_: vec4<f32>;
    var phi_451_: vec4<f32>;
    var phi_453_: vec4<f32>;
    var phi_455_: u32;
    var phi_9688_: bool;
    var local_34_: vec4<f32>;
    var phi_8666_: bool;
    var local_35_: vec4<f32>;
    var phi_8683_: bool;
    var local_36_: vec4<f32>;
    var phi_8700_: bool;
    var local_37_: vec4<f32>;
    var phi_8717_: bool;
    var local_38_: vec4<f32>;
    var phi_8746_: bool;
    var local_39_: vec4<f32>;
    var phi_8763_: bool;
    var local_40_: vec4<f32>;
    var phi_8780_: bool;
    var local_41_: vec4<f32>;
    var phi_8797_: bool;
    var local_42_: vec4<f32>;
    var phi_8851_: bool;
    var local_43_: vec4<f32>;
    var phi_8868_: bool;
    var local_44_: vec4<f32>;
    var phi_8885_: bool;
    var local_45_: vec4<f32>;
    var phi_8902_: bool;
    var local_46_: vec4<f32>;
    var phi_8931_: bool;
    var local_47_: vec4<f32>;
    var phi_8948_: bool;
    var local_48_: vec4<f32>;
    var phi_8965_: bool;
    var local_49_: vec4<f32>;
    var phi_8982_: bool;
    var local_50_: vec4<f32>;
    var local_51_: vec4<f32>;
    var local_52_: vec4<f32>;
    var local_53_: vec4<f32>;
    var local_54_: vec4<f32>;
    var local_55_: vec4<f32>;
    var local_56_: vec4<f32>;
    var local_57_: vec4<f32>;

    switch bitcast<i32>(0u) {
        default: {
            let _e81_ = wg_id_1_;
            let _e82_ = local_id_1_;
            let _e84_ = arrayLength((&inputs.member));
            let _e86_ = arrayLength((&mod_inputs.member));
            let _e88_ = arrayLength((&stage_params.member));
            let _e90_ = arrayLength((&tile_checkpoints.member));
            let _e92_ = arrayLength((&outputs.member));
            let _e94_ = arrayLength((&aux_outputs.member));
            let _e96_ = (_e82_.x & 255u);
            let _e101_ = uniforms.member.member_2_;
            let _e104_ = uniforms.member.member_3_;
            let _e107_ = uniforms.member.member;
            let _e110_ = uniforms.member.member_1_;
            if (_e81_.y >= _e101_) {
            } else {
                if (_e81_.z >= _e104_) {
                } else {
                    if (_e110_ == 0u) {
                    } else {
                        if (_e107_ == 0u) {
                        } else {
                            let _e116_ = ((_e81_.z * _e101_) + _e81_.y);
                            let _e119_ = uniforms.member.member_7_;
                            let _e121_ = ((_e119_ & 1u) != 0u);
                            let _e125_ = ((_e119_ & 4u) != 0u);
                            let _e128_ = uniforms.member.member_6_;
                            let _e129_ = select(2u, 1u, _e121_);
                            let _e130_ = select(6u, 3u, _e121_);
                            let _e131_ = select(4u, 2u, _e121_);
                            let _e132_ = (_e116_ * 16u);
                            let _e133_ = (_e132_ < _e88_);
                            if _e133_ {
                                if _e133_ {
                                } else {
                                    break;
                                }
                                let _e136_ = stage_params.member[_e132_];
                                phi_180_ = _e136_;
                            } else {
                                phi_180_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e138_ = phi_180_;
                            let _e139_ = (_e132_ + 1u);
                            let _e140_ = (_e139_ < _e88_);
                            if _e140_ {
                                if _e140_ {
                                } else {
                                    break;
                                }
                                let _e143_ = stage_params.member[_e139_];
                                phi_193_ = _e143_;
                            } else {
                                phi_193_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e145_ = phi_193_;
                            let _e146_ = (_e132_ + 2u);
                            let _e147_ = (_e146_ < _e88_);
                            if _e147_ {
                                if _e147_ {
                                } else {
                                    break;
                                }
                                let _e150_ = stage_params.member[_e146_];
                                phi_206_ = _e150_;
                            } else {
                                phi_206_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e152_ = phi_206_;
                            let _e153_ = (_e132_ + 3u);
                            let _e154_ = (_e153_ < _e88_);
                            if _e154_ {
                                if _e154_ {
                                } else {
                                    break;
                                }
                                let _e157_ = stage_params.member[_e153_];
                                phi_219_ = _e157_;
                            } else {
                                phi_219_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e159_ = phi_219_;
                            let _e160_ = (_e132_ + 4u);
                            let _e161_ = (_e160_ < _e88_);
                            if _e161_ {
                                if _e161_ {
                                } else {
                                    break;
                                }
                                let _e164_ = stage_params.member[_e160_];
                                phi_232_ = _e164_;
                            } else {
                                phi_232_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e166_ = phi_232_;
                            let _e167_ = (_e132_ + 5u);
                            let _e168_ = (_e167_ < _e88_);
                            if _e168_ {
                                if _e168_ {
                                } else {
                                    break;
                                }
                                let _e171_ = stage_params.member[_e167_];
                                phi_245_ = _e171_;
                            } else {
                                phi_245_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e173_ = phi_245_;
                            let _e174_ = (_e132_ + 6u);
                            let _e175_ = (_e174_ < _e88_);
                            if _e175_ {
                                if _e175_ {
                                } else {
                                    break;
                                }
                                let _e178_ = stage_params.member[_e174_];
                                phi_258_ = _e178_;
                            } else {
                                phi_258_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e180_ = phi_258_;
                            let _e181_ = (_e132_ + 7u);
                            let _e182_ = (_e181_ < _e88_);
                            if _e182_ {
                                if _e182_ {
                                } else {
                                    break;
                                }
                                let _e185_ = stage_params.member[_e181_];
                                phi_271_ = _e185_;
                            } else {
                                phi_271_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e187_ = phi_271_;
                            let _e188_ = (_e132_ + 8u);
                            let _e189_ = (_e188_ < _e88_);
                            if _e189_ {
                                if _e189_ {
                                } else {
                                    break;
                                }
                                let _e192_ = stage_params.member[_e188_];
                                phi_284_ = _e192_;
                            } else {
                                phi_284_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e194_ = phi_284_;
                            let _e195_ = (_e132_ + 9u);
                            let _e196_ = (_e195_ < _e88_);
                            if _e196_ {
                                if _e196_ {
                                } else {
                                    break;
                                }
                                let _e199_ = stage_params.member[_e195_];
                                phi_297_ = _e199_;
                            } else {
                                phi_297_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e201_ = phi_297_;
                            let _e202_ = (_e132_ + 10u);
                            let _e203_ = (_e202_ < _e88_);
                            if _e203_ {
                                if _e203_ {
                                } else {
                                    break;
                                }
                                let _e206_ = stage_params.member[_e202_];
                                phi_310_ = _e206_;
                            } else {
                                phi_310_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e208_ = phi_310_;
                            let _e209_ = (_e132_ + 11u);
                            let _e210_ = (_e209_ < _e88_);
                            if _e210_ {
                                if _e210_ {
                                } else {
                                    break;
                                }
                                let _e213_ = stage_params.member[_e209_];
                                phi_323_ = _e213_;
                            } else {
                                phi_323_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e215_ = phi_323_;
                            let _e216_ = (_e132_ + 12u);
                            let _e217_ = (_e216_ < _e88_);
                            if _e217_ {
                                if _e217_ {
                                } else {
                                    break;
                                }
                                let _e220_ = stage_params.member[_e216_];
                                phi_336_ = _e220_;
                            } else {
                                phi_336_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e222_ = phi_336_;
                            let _e224_ = (_e132_ + 13u);
                            let _e225_ = (_e224_ < _e88_);
                            if _e225_ {
                                if _e225_ {
                                } else {
                                    break;
                                }
                                let _e228_ = stage_params.member[_e224_];
                                phi_350_ = _e228_;
                            } else {
                                phi_350_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e230_ = phi_350_;
                            let _e231_ = (_e132_ + 14u);
                            let _e232_ = (_e231_ < _e88_);
                            if _e232_ {
                                if _e232_ {
                                } else {
                                    break;
                                }
                                let _e235_ = stage_params.member[_e231_];
                                phi_363_ = _e235_;
                            } else {
                                phi_363_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e237_ = phi_363_;
                            let _e240_ = ((_e116_ * (_e110_ + 1u)) * 4u);
                            let _e243_ = uniforms.member.member_5_;
                            let _e245_ = select(_e243_, _e110_, (_e243_ == 0u));
                            let _e248_ = uniforms.member.member_4_;
                            let _e251_ = (_e248_ + (_e81_.x * _e245_));
                            if (_e251_ >= _e110_) {
                            } else {
                                let _e253_ = (_e251_ + _e245_);
                                let _e255_ = select(_e110_, _e253_, (_e253_ < _e110_));
                                let _e257_ = (_e240_ + (_e251_ * 4u));
                                let _e258_ = (_e257_ < _e90_);
                                if _e258_ {
                                    if _e258_ {
                                    } else {
                                        break;
                                    }
                                    let _e261_ = tile_checkpoints.member[_e257_];
                                    phi_404_ = _e261_;
                                } else {
                                    phi_404_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e263_ = phi_404_;
                                let _e264_ = (_e257_ + 1u);
                                let _e265_ = (_e264_ < _e90_);
                                if _e265_ {
                                    if _e265_ {
                                    } else {
                                        break;
                                    }
                                    let _e268_ = tile_checkpoints.member[_e264_];
                                    phi_417_ = _e268_;
                                } else {
                                    phi_417_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e270_ = phi_417_;
                                let _e271_ = (_e257_ + 2u);
                                let _e272_ = (_e271_ < _e90_);
                                if _e272_ {
                                    if _e272_ {
                                    } else {
                                        break;
                                    }
                                    let _e275_ = tile_checkpoints.member[_e271_];
                                    phi_430_ = _e275_;
                                } else {
                                    phi_430_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e277_ = phi_430_;
                                let _e278_ = (_e257_ + 3u);
                                let _e279_ = (_e278_ < _e90_);
                                if _e279_ {
                                    if _e279_ {
                                    } else {
                                        break;
                                    }
                                    let _e282_ = tile_checkpoints.member[_e278_];
                                    phi_443_ = _e282_;
                                } else {
                                    phi_443_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e284_ = phi_443_;
                                phi_9142_ = false;
                                phi_445_ = _e284_;
                                phi_448_ = _e277_;
                                phi_450_ = _e270_;
                                phi_452_ = _e263_;
                                phi_454_ = _e251_;
                                loop {
                                    let _e286_ = phi_9142_;
                                    let _e288_ = phi_445_;
                                    let _e290_ = phi_448_;
                                    let _e292_ = phi_450_;
                                    let _e294_ = phi_452_;
                                    let _e296_ = phi_454_;
                                    local_34_ = _e294_;
                                    local_35_ = _e294_;
                                    local_36_ = _e294_;
                                    local_37_ = _e294_;
                                    local_38_ = _e292_;
                                    local_39_ = _e292_;
                                    local_40_ = _e292_;
                                    local_41_ = _e292_;
                                    local_42_ = _e290_;
                                    local_43_ = _e290_;
                                    local_44_ = _e290_;
                                    local_45_ = _e290_;
                                    local_46_ = _e288_;
                                    local_47_ = _e288_;
                                    local_48_ = _e288_;
                                    local_49_ = _e288_;
                                    let _e297_ = (_e296_ < _e255_);
                                    if _e297_ {
                                        let _e298_ = (_e296_ * 256u);
                                        let _e299_ = (_e298_ + _e96_);
                                        let _e300_ = (_e299_ < _e107_);
                                        if (_e298_ >= _e107_) {
                                            phi_475_ = 0u;
                                        } else {
                                            let _e302_ = (_e107_ - _e298_);
                                            phi_475_ = select(_e302_, 256u, (_e302_ > 256u));
                                        }
                                        let _e306_ = phi_475_;
                                        if (_e296_ > _e251_) {
                                            if (_e96_ == 0u) {
                                                let _e310_ = (_e240_ + (_e296_ * 4u));
                                                let _e312_ = bitcast<u32>(_e294_.x);
                                                let _e313_ = (_e312_ & 2139095040u);
                                                if (_e313_ == 2139095040u) {
                                                    phi_497_ = true;
                                                } else {
                                                    phi_497_ = (_e313_ == 0u);
                                                }
                                                let _e317_ = phi_497_;
                                                let _e321_ = bitcast<u32>(_e294_.y);
                                                let _e322_ = (_e321_ & 2139095040u);
                                                if (_e322_ == 2139095040u) {
                                                    phi_514_ = true;
                                                } else {
                                                    phi_514_ = (_e322_ == 0u);
                                                }
                                                let _e326_ = phi_514_;
                                                let _e330_ = bitcast<u32>(_e294_.z);
                                                let _e331_ = (_e330_ & 2139095040u);
                                                if (_e331_ == 2139095040u) {
                                                    phi_531_ = true;
                                                } else {
                                                    phi_531_ = (_e331_ == 0u);
                                                }
                                                let _e335_ = phi_531_;
                                                let _e339_ = bitcast<u32>(_e294_.w);
                                                let _e340_ = (_e339_ & 2139095040u);
                                                if (_e340_ == 2139095040u) {
                                                    phi_548_ = true;
                                                } else {
                                                    phi_548_ = (_e340_ == 0u);
                                                }
                                                let _e344_ = phi_548_;
                                                let _e348_ = (_e310_ < _e90_);
                                                if _e348_ {
                                                    if _e348_ {
                                                    } else {
                                                        phi_9688_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e310_] = vec4<f32>(bitcast<f32>(select(_e312_, 0u, _e317_)), bitcast<f32>(select(_e321_, 0u, _e326_)), bitcast<f32>(select(_e330_, 0u, _e335_)), bitcast<f32>(select(_e339_, 0u, _e344_)));
                                                }
                                                let _e351_ = (_e310_ + 1u);
                                                let _e353_ = bitcast<u32>(_e292_.x);
                                                let _e354_ = (_e353_ & 2139095040u);
                                                if (_e354_ == 2139095040u) {
                                                    phi_577_ = true;
                                                } else {
                                                    phi_577_ = (_e354_ == 0u);
                                                }
                                                let _e358_ = phi_577_;
                                                let _e362_ = bitcast<u32>(_e292_.y);
                                                let _e363_ = (_e362_ & 2139095040u);
                                                if (_e363_ == 2139095040u) {
                                                    phi_594_ = true;
                                                } else {
                                                    phi_594_ = (_e363_ == 0u);
                                                }
                                                let _e367_ = phi_594_;
                                                let _e371_ = bitcast<u32>(_e292_.z);
                                                let _e372_ = (_e371_ & 2139095040u);
                                                if (_e372_ == 2139095040u) {
                                                    phi_611_ = true;
                                                } else {
                                                    phi_611_ = (_e372_ == 0u);
                                                }
                                                let _e376_ = phi_611_;
                                                let _e380_ = bitcast<u32>(_e292_.w);
                                                let _e381_ = (_e380_ & 2139095040u);
                                                if (_e381_ == 2139095040u) {
                                                    phi_628_ = true;
                                                } else {
                                                    phi_628_ = (_e381_ == 0u);
                                                }
                                                let _e385_ = phi_628_;
                                                let _e389_ = (_e351_ < _e90_);
                                                if _e389_ {
                                                    if _e389_ {
                                                    } else {
                                                        phi_9688_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e351_] = vec4<f32>(bitcast<f32>(select(_e353_, 0u, _e358_)), bitcast<f32>(select(_e362_, 0u, _e367_)), bitcast<f32>(select(_e371_, 0u, _e376_)), bitcast<f32>(select(_e380_, 0u, _e385_)));
                                                }
                                                if _e121_ {
                                                    let _e474_ = (_e310_ + 2u);
                                                    let _e475_ = (_e474_ < _e90_);
                                                    if _e475_ {
                                                        if _e475_ {
                                                        } else {
                                                            phi_9688_ = true;
                                                            break;
                                                        }
                                                        tile_checkpoints.member[_e474_] = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e478_ = (_e310_ + 3u);
                                                    let _e479_ = (_e478_ < _e90_);
                                                    if _e479_ {
                                                        if _e479_ {
                                                        } else {
                                                            phi_9688_ = true;
                                                            break;
                                                        }
                                                        tile_checkpoints.member[_e478_] = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                } else {
                                                    let _e392_ = (_e310_ + 2u);
                                                    let _e394_ = bitcast<u32>(_e290_.x);
                                                    let _e395_ = (_e394_ & 2139095040u);
                                                    if (_e395_ == 2139095040u) {
                                                        phi_682_ = true;
                                                    } else {
                                                        phi_682_ = (_e395_ == 0u);
                                                    }
                                                    let _e399_ = phi_682_;
                                                    let _e403_ = bitcast<u32>(_e290_.y);
                                                    let _e404_ = (_e403_ & 2139095040u);
                                                    if (_e404_ == 2139095040u) {
                                                        phi_699_ = true;
                                                    } else {
                                                        phi_699_ = (_e404_ == 0u);
                                                    }
                                                    let _e408_ = phi_699_;
                                                    let _e412_ = bitcast<u32>(_e290_.z);
                                                    let _e413_ = (_e412_ & 2139095040u);
                                                    if (_e413_ == 2139095040u) {
                                                        phi_716_ = true;
                                                    } else {
                                                        phi_716_ = (_e413_ == 0u);
                                                    }
                                                    let _e417_ = phi_716_;
                                                    let _e421_ = bitcast<u32>(_e290_.w);
                                                    let _e422_ = (_e421_ & 2139095040u);
                                                    if (_e422_ == 2139095040u) {
                                                        phi_733_ = true;
                                                    } else {
                                                        phi_733_ = (_e422_ == 0u);
                                                    }
                                                    let _e426_ = phi_733_;
                                                    let _e430_ = (_e392_ < _e90_);
                                                    if _e430_ {
                                                        if _e430_ {
                                                        } else {
                                                            phi_9688_ = true;
                                                            break;
                                                        }
                                                        tile_checkpoints.member[_e392_] = vec4<f32>(bitcast<f32>(select(_e394_, 0u, _e399_)), bitcast<f32>(select(_e403_, 0u, _e408_)), bitcast<f32>(select(_e412_, 0u, _e417_)), bitcast<f32>(select(_e421_, 0u, _e426_)));
                                                    }
                                                    let _e433_ = (_e310_ + 3u);
                                                    let _e435_ = bitcast<u32>(_e288_.x);
                                                    let _e436_ = (_e435_ & 2139095040u);
                                                    if (_e436_ == 2139095040u) {
                                                        phi_762_ = true;
                                                    } else {
                                                        phi_762_ = (_e436_ == 0u);
                                                    }
                                                    let _e440_ = phi_762_;
                                                    let _e444_ = bitcast<u32>(_e288_.y);
                                                    let _e445_ = (_e444_ & 2139095040u);
                                                    if (_e445_ == 2139095040u) {
                                                        phi_779_ = true;
                                                    } else {
                                                        phi_779_ = (_e445_ == 0u);
                                                    }
                                                    let _e449_ = phi_779_;
                                                    let _e453_ = bitcast<u32>(_e288_.z);
                                                    let _e454_ = (_e453_ & 2139095040u);
                                                    if (_e454_ == 2139095040u) {
                                                        phi_796_ = true;
                                                    } else {
                                                        phi_796_ = (_e454_ == 0u);
                                                    }
                                                    let _e458_ = phi_796_;
                                                    let _e462_ = bitcast<u32>(_e288_.w);
                                                    let _e463_ = (_e462_ & 2139095040u);
                                                    if (_e463_ == 2139095040u) {
                                                        phi_813_ = true;
                                                    } else {
                                                        phi_813_ = (_e463_ == 0u);
                                                    }
                                                    let _e467_ = phi_813_;
                                                    let _e471_ = (_e433_ < _e90_);
                                                    if _e471_ {
                                                        if _e471_ {
                                                        } else {
                                                            phi_9688_ = true;
                                                            break;
                                                        }
                                                        tile_checkpoints.member[_e433_] = vec4<f32>(bitcast<f32>(select(_e435_, 0u, _e440_)), bitcast<f32>(select(_e444_, 0u, _e449_)), bitcast<f32>(select(_e453_, 0u, _e458_)), bitcast<f32>(select(_e462_, 0u, _e467_)));
                                                    }
                                                }
                                            }
                                        }
                                        workgroupBarrier();
                                        let _e483_ = ((_e116_ * _e107_) + _e299_);
                                        if (_e128_ == 3u) {
                                            if _e300_ {
                                                let _e4160_ = (_e483_ < _e84_);
                                                if _e4160_ {
                                                    if _e4160_ {
                                                    } else {
                                                        phi_9688_ = true;
                                                        break;
                                                    }
                                                    let _e4163_ = inputs.member[_e483_];
                                                    phi_850_ = _e4163_;
                                                } else {
                                                    phi_850_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e4165_ = phi_850_;
                                                phi_851_ = _e4165_;
                                            } else {
                                                phi_851_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e4167_ = phi_851_;
                                            if _e300_ {
                                                let _e4170_ = bitcast<u32>(_e4167_.x);
                                                let _e4171_ = (_e4170_ & 2139095040u);
                                                if (_e4171_ == 2139095040u) {
                                                    phi_867_ = true;
                                                } else {
                                                    phi_867_ = (_e4171_ == 0u);
                                                }
                                                let _e4175_ = phi_867_;
                                                phi_873_ = bitcast<f32>(select(_e4170_, 0u, _e4175_));
                                            } else {
                                                phi_873_ = 0f;
                                            }
                                            let _e4179_ = phi_873_;
                                            if _e300_ {
                                                if _e121_ {
                                                    phi_896_ = f32();
                                                } else {
                                                    let _e4180_ = bitcast<u32>(_e4167_.y);
                                                    let _e4181_ = (_e4180_ & 2139095040u);
                                                    if (_e4181_ == 2139095040u) {
                                                        phi_890_ = true;
                                                    } else {
                                                        phi_890_ = (_e4181_ == 0u);
                                                    }
                                                    let _e4185_ = phi_890_;
                                                    phi_896_ = bitcast<f32>(select(_e4180_, 0u, _e4185_));
                                                }
                                                let _e4189_ = phi_896_;
                                                phi_897_ = _e4189_;
                                            } else {
                                                phi_897_ = f32();
                                            }
                                            let _e4191_ = phi_897_;
                                            phi_9588_ = _e286_;
                                            phi_904_ = _e288_;
                                            phi_907_ = _e290_;
                                            phi_909_ = _e292_;
                                            phi_911_ = _e294_;
                                            phi_913_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_915_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_917_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_919_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_921_ = select(_e4191_, 0f, select(true, _e121_, _e300_));
                                            phi_923_ = _e4179_;
                                            phi_925_ = 0u;
                                            loop {
                                                let _e4195_ = phi_9588_;
                                                let _e4197_ = phi_904_;
                                                let _e4199_ = phi_907_;
                                                let _e4201_ = phi_909_;
                                                let _e4203_ = phi_911_;
                                                let _e4205_ = phi_913_;
                                                let _e4207_ = phi_915_;
                                                let _e4209_ = phi_917_;
                                                let _e4211_ = phi_919_;
                                                let _e4213_ = phi_921_;
                                                let _e4215_ = phi_923_;
                                                let _e4217_ = phi_925_;
                                                local_28_ = _e4211_;
                                                local_29_ = _e4209_;
                                                local_30_ = _e4207_;
                                                local_31_ = _e4205_;
                                                local_32_ = _e4215_;
                                                local_33_ = _e4213_;
                                                local_50_ = _e4197_;
                                                local_52_ = _e4199_;
                                                local_54_ = _e4201_;
                                                local_56_ = _e4203_;
                                                let _e4218_ = (_e4217_ < 4u);
                                                if _e4218_ {
                                                    let _e4219_ = (_e4217_ & 3u);
                                                    switch bitcast<i32>(_e4219_) {
                                                        case 0: {
                                                            phi_943_ = _e138_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_943_ = _e138_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_943_ = _e138_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_943_ = _e138_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4226_ = phi_943_;
                                                    let _e4227_ = bitcast<u32>(_e4226_);
                                                    let _e4228_ = (_e4227_ & 2139095040u);
                                                    let _e4229_ = (_e4228_ == 2139095040u);
                                                    if _e4229_ {
                                                        if ((_e4227_ & 2147483647u) > 2139095040u) {
                                                            phi_1009_ = 0.00001f;
                                                        } else {
                                                            if ((_e4227_ & 2147483648u) == 0u) {
                                                                phi_1008_ = 64f;
                                                            } else {
                                                                phi_1008_ = 0.00001f;
                                                            }
                                                            let _e4246_ = phi_1008_;
                                                            phi_1009_ = _e4246_;
                                                        }
                                                        let _e4248_ = phi_1009_;
                                                        phi_1068_ = _e4248_;
                                                    } else {
                                                        if (_e4226_ < 0.00001f) {
                                                            phi_1067_ = 0.00001f;
                                                        } else {
                                                            if (_e4226_ > 64f) {
                                                                phi_1066_ = 64f;
                                                            } else {
                                                                if _e4229_ {
                                                                    phi_1060_ = true;
                                                                } else {
                                                                    phi_1060_ = (_e4228_ == 0u);
                                                                }
                                                                let _e4234_ = phi_1060_;
                                                                phi_1066_ = bitcast<f32>(select(_e4227_, 0u, _e4234_));
                                                            }
                                                            let _e4238_ = phi_1066_;
                                                            phi_1067_ = _e4238_;
                                                        }
                                                        let _e4240_ = phi_1067_;
                                                        phi_1068_ = _e4240_;
                                                    }
                                                    let _e4250_ = phi_1068_;
                                                    switch bitcast<i32>(_e4219_) {
                                                        case 0: {
                                                            phi_1079_ = _e145_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_1079_ = _e145_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_1079_ = _e145_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_1079_ = _e145_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e4257_ = phi_1079_;
                                                    let _e4258_ = bitcast<u32>(_e4257_);
                                                    let _e4259_ = (_e4258_ & 2139095040u);
                                                    let _e4260_ = (_e4259_ == 2139095040u);
                                                    if _e4260_ {
                                                        if ((_e4258_ & 2147483647u) > 2139095040u) {
                                                            phi_1145_ = 0.01f;
                                                        } else {
                                                            if ((_e4258_ & 2147483648u) == 0u) {
                                                                phi_1144_ = 8f;
                                                            } else {
                                                                phi_1144_ = 0.01f;
                                                            }
                                                            let _e4277_ = phi_1144_;
                                                            phi_1145_ = _e4277_;
                                                        }
                                                        let _e4279_ = phi_1145_;
                                                        phi_1204_ = _e4279_;
                                                    } else {
                                                        if (_e4257_ < 0.01f) {
                                                            phi_1203_ = 0.01f;
                                                        } else {
                                                            if (_e4257_ > 8f) {
                                                                phi_1202_ = 8f;
                                                            } else {
                                                                if _e4260_ {
                                                                    phi_1196_ = true;
                                                                } else {
                                                                    phi_1196_ = (_e4259_ == 0u);
                                                                }
                                                                let _e4265_ = phi_1196_;
                                                                phi_1202_ = bitcast<f32>(select(_e4258_, 0u, _e4265_));
                                                            }
                                                            let _e4269_ = phi_1202_;
                                                            phi_1203_ = _e4269_;
                                                        }
                                                        let _e4271_ = phi_1203_;
                                                        phi_1204_ = _e4271_;
                                                    }
                                                    let _e4281_ = phi_1204_;
                                                    let _e4284_ = (1f + (_e4250_ * (_e4250_ + _e4281_)));
                                                    let _e4287_ = bitcast<f32>((2129859011u - bitcast<u32>(_e4284_)));
                                                    let _e4291_ = (_e4287_ + (_e4287_ * (1f - (_e4284_ * _e4287_))));
                                                    let _e4295_ = (_e4291_ + (_e4291_ * (1f - (_e4284_ * _e4291_))));
                                                    let _e4296_ = (_e4250_ * _e4295_);
                                                    let _e4297_ = (_e4250_ * _e4296_);
                                                    let _e4298_ = (_e4281_ + _e4281_);
                                                    if _e121_ {
                                                        switch bitcast<i32>(_e4219_) {
                                                            case 0: {
                                                                phi_1235_ = _e4203_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1235_ = _e4203_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1235_ = _e4203_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1235_ = _e4203_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e4845_ = phi_1235_;
                                                        switch bitcast<i32>(_e4219_) {
                                                            case 0: {
                                                                phi_1246_ = _e4201_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1246_ = _e4201_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1246_ = _e4201_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1246_ = _e4201_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e4852_ = phi_1246_;
                                                        let _e4853_ = array<f32, 2>(_e4845_, _e4852_);
                                                        let _e4854_ = (_e96_ & 255u);
                                                        let _e4855_ = (_e4296_ + _e4296_);
                                                        let _e4856_ = (_e4297_ + _e4297_);
                                                        let _e4858_ = ((_e4295_ + _e4295_) - 1f);
                                                        let _e4859_ = -(_e4855_);
                                                        let _e4860_ = (1f - _e4856_);
                                                        if _e300_ {
                                                            phi_1259_ = (_e4855_ * _e4215_);
                                                        } else {
                                                            phi_1259_ = 0f;
                                                        }
                                                        let _e4863_ = phi_1259_;
                                                        if _e300_ {
                                                            phi_1264_ = (_e4856_ * _e4215_);
                                                        } else {
                                                            phi_1264_ = 0f;
                                                        }
                                                        let _e4866_ = phi_1264_;
                                                        let _e4867_ = (_e4854_ == 0u);
                                                        if _e4867_ {
                                                            if (_e306_ > 0u) {
                                                                phi_1281_ = (_e4866_ + ((_e4855_ * _e4845_) + (_e4860_ * _e4852_)));
                                                                phi_1282_ = (_e4863_ + ((_e4858_ * _e4845_) + (_e4859_ * _e4852_)));
                                                            } else {
                                                                phi_1281_ = _e4866_;
                                                                phi_1282_ = _e4863_;
                                                            }
                                                            let _e4878_ = phi_1281_;
                                                            let _e4880_ = phi_1282_;
                                                            phi_1283_ = _e4878_;
                                                            phi_1284_ = _e4880_;
                                                        } else {
                                                            phi_1283_ = _e4866_;
                                                            phi_1284_ = _e4863_;
                                                        }
                                                        let _e4882_ = phi_1283_;
                                                        let _e4884_ = phi_1284_;
                                                        let _e4885_ = (_e4854_ < 1024u);
                                                        if _e4885_ {
                                                        } else {
                                                            phi_9635_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4854_] = _e4884_;
                                                        let _e4887_ = (256u + _e4854_);
                                                        let _e4888_ = (_e4887_ < 1024u);
                                                        if _e4888_ {
                                                        } else {
                                                            phi_9635_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4887_] = _e4882_;
                                                        workgroupBarrier();
                                                        phi_1299_ = _e4860_;
                                                        phi_1302_ = _e4855_;
                                                        phi_1304_ = _e4859_;
                                                        phi_1306_ = _e4858_;
                                                        phi_1308_ = 1u;
                                                        phi_1310_ = _e4882_;
                                                        phi_1312_ = _e4884_;
                                                        loop {
                                                            let _e4891_ = phi_1299_;
                                                            let _e4893_ = phi_1302_;
                                                            let _e4895_ = phi_1304_;
                                                            let _e4897_ = phi_1306_;
                                                            let _e4899_ = phi_1308_;
                                                            let _e4901_ = phi_1310_;
                                                            let _e4903_ = phi_1312_;
                                                            let _e4904_ = (_e4899_ < 256u);
                                                            if _e4904_ {
                                                                if (_e4854_ >= _e4899_) {
                                                                    let _e4907_ = ((_e4854_ - _e4899_) & 255u);
                                                                    if (_e4907_ < 1024u) {
                                                                    } else {
                                                                        phi_9625_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4910_ = scan_scratch[_e4907_];
                                                                    let _e4911_ = (256u + _e4907_);
                                                                    if (_e4911_ < 1024u) {
                                                                    } else {
                                                                        phi_9625_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4914_ = scan_scratch[_e4911_];
                                                                    phi_1349_ = (((_e4893_ * _e4910_) + (_e4891_ * _e4914_)) + _e4901_);
                                                                    phi_1350_ = (((_e4897_ * _e4910_) + (_e4895_ * _e4914_)) + _e4903_);
                                                                } else {
                                                                    phi_1349_ = _e4901_;
                                                                    phi_1350_ = _e4903_;
                                                                }
                                                                let _e4924_ = phi_1349_;
                                                                let _e4926_ = phi_1350_;
                                                                workgroupBarrier();
                                                                if _e4885_ {
                                                                } else {
                                                                    phi_9625_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e4854_] = _e4926_;
                                                                if _e4888_ {
                                                                } else {
                                                                    phi_9625_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e4887_] = _e4924_;
                                                                let _e4930_ = (_e4897_ + _e4891_);
                                                                workgroupBarrier();
                                                                phi_1300_ = ((_e4893_ * _e4895_) + (_e4891_ * _e4891_));
                                                                phi_1303_ = (_e4893_ * _e4930_);
                                                                phi_1305_ = (_e4895_ * _e4930_);
                                                                phi_1307_ = ((_e4897_ * _e4897_) + (_e4895_ * _e4893_));
                                                                phi_1309_ = (_e4899_ << bitcast<u32>(1i));
                                                                phi_1311_ = _e4924_;
                                                                phi_1313_ = _e4926_;
                                                            } else {
                                                                phi_1300_ = f32();
                                                                phi_1303_ = f32();
                                                                phi_1305_ = f32();
                                                                phi_1307_ = f32();
                                                                phi_1309_ = u32();
                                                                phi_1311_ = f32();
                                                                phi_1313_ = f32();
                                                            }
                                                            let _e4939_ = phi_1300_;
                                                            let _e4941_ = phi_1303_;
                                                            let _e4943_ = phi_1305_;
                                                            let _e4945_ = phi_1307_;
                                                            let _e4947_ = phi_1309_;
                                                            let _e4949_ = phi_1311_;
                                                            let _e4951_ = phi_1313_;
                                                            phi_1299_ = _e4939_;
                                                            phi_1302_ = _e4941_;
                                                            phi_1304_ = _e4943_;
                                                            phi_1306_ = _e4945_;
                                                            phi_1308_ = _e4947_;
                                                            phi_1310_ = _e4949_;
                                                            phi_1312_ = _e4951_;
                                                            phi_9625_ = _e4195_;
                                                            if !(_e4904_) {
                                                                break;
                                                            }
                                                        }
                                                        let _e4954_ = phi_9625_;
                                                        phi_9635_ = _e4954_;
                                                        if _e4954_ {
                                                            break;
                                                        }
                                                        if _e4867_ {
                                                            phi_1399_ = _e4853_;
                                                        } else {
                                                            let _e4956_ = ((_e4854_ - 1u) & 255u);
                                                            if (_e4956_ < 1024u) {
                                                            } else {
                                                                phi_9635_ = true;
                                                                break;
                                                            }
                                                            let _e4959_ = scan_scratch[_e4956_];
                                                            let _e4960_ = (256u + _e4956_);
                                                            if (_e4960_ < 1024u) {
                                                            } else {
                                                                phi_9635_ = true;
                                                                break;
                                                            }
                                                            let _e4963_ = scan_scratch[_e4960_];
                                                            phi_1399_ = array<f32, 2>(_e4959_, _e4963_);
                                                        }
                                                        let _e4966_ = phi_1399_;
                                                        if (_e306_ > 0u) {
                                                            if (_e306_ <= 256u) {
                                                                phi_1409_ = (_e306_ - 1u);
                                                            } else {
                                                                phi_1409_ = 255u;
                                                            }
                                                            let _e4971_ = phi_1409_;
                                                            if (_e4971_ < 1024u) {
                                                            } else {
                                                                phi_9635_ = true;
                                                                break;
                                                            }
                                                            let _e4974_ = scan_scratch[_e4971_];
                                                            let _e4975_ = bitcast<u32>(_e4974_);
                                                            let _e4976_ = (_e4975_ & 2139095040u);
                                                            if (_e4976_ == 2139095040u) {
                                                                phi_1427_ = true;
                                                            } else {
                                                                phi_1427_ = (_e4976_ == 0u);
                                                            }
                                                            let _e4980_ = phi_1427_;
                                                            let _e4983_ = (256u + _e4971_);
                                                            if (_e4983_ < 1024u) {
                                                            } else {
                                                                phi_9635_ = true;
                                                                break;
                                                            }
                                                            let _e4986_ = scan_scratch[_e4983_];
                                                            let _e4987_ = bitcast<u32>(_e4986_);
                                                            let _e4988_ = (_e4987_ & 2139095040u);
                                                            if (_e4988_ == 2139095040u) {
                                                                phi_1451_ = true;
                                                            } else {
                                                                phi_1451_ = (_e4988_ == 0u);
                                                            }
                                                            let _e4992_ = phi_1451_;
                                                            phi_1458_ = array<f32, 2>(bitcast<f32>(select(_e4975_, 0u, _e4980_)), bitcast<f32>(select(_e4987_, 0u, _e4992_)));
                                                        } else {
                                                            phi_1458_ = _e4853_;
                                                        }
                                                        let _e4997_ = phi_1458_;
                                                        workgroupBarrier();
                                                        switch bitcast<i32>(_e4219_) {
                                                            case 0: {
                                                                phi_1470_ = vec4<f32>(_e4997_[0], _e4203_.y, _e4203_.z, _e4203_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1470_ = vec4<f32>(_e4203_.x, _e4997_[0], _e4203_.z, _e4203_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1470_ = vec4<f32>(_e4203_.x, _e4203_.y, _e4997_[0], _e4203_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1470_ = vec4<f32>(_e4203_.x, _e4203_.y, _e4203_.z, _e4997_[0]);
                                                                break;
                                                            }
                                                        }
                                                        let _e5021_ = phi_1470_;
                                                        switch bitcast<i32>(_e4219_) {
                                                            case 0: {
                                                                phi_1482_ = vec4<f32>(_e4997_[1], _e4201_.y, _e4201_.z, _e4201_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1482_ = vec4<f32>(_e4201_.x, _e4997_[1], _e4201_.z, _e4201_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1482_ = vec4<f32>(_e4201_.x, _e4201_.y, _e4997_[1], _e4201_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1482_ = vec4<f32>(_e4201_.x, _e4201_.y, _e4201_.z, _e4997_[1]);
                                                                break;
                                                            }
                                                        }
                                                        let _e5045_ = phi_1482_;
                                                        if _e300_ {
                                                            let _e5047_ = (_e4215_ - _e4966_[1]);
                                                            let _e5051_ = ((_e4295_ * _e4966_[0]) + (_e4296_ * _e5047_));
                                                            let _e5056_ = bitcast<u32>(((_e4966_[1] + (_e4296_ * _e4966_[0])) + (_e4297_ * _e5047_)));
                                                            let _e5057_ = (_e5056_ & 2139095040u);
                                                            if (_e5057_ == 2139095040u) {
                                                                phi_1508_ = true;
                                                            } else {
                                                                phi_1508_ = (_e5057_ == 0u);
                                                            }
                                                            let _e5061_ = phi_1508_;
                                                            let _e5063_ = bitcast<f32>(select(_e5056_, 0u, _e5061_));
                                                            switch bitcast<i32>(_e4219_) {
                                                                case 0: {
                                                                    phi_1524_ = vec4<f32>(_e5063_, _e4211_.y, _e4211_.z, _e4211_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_1524_ = vec4<f32>(_e4211_.x, _e5063_, _e4211_.z, _e4211_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_1524_ = vec4<f32>(_e4211_.x, _e4211_.y, _e5063_, _e4211_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_1524_ = vec4<f32>(_e4211_.x, _e4211_.y, _e4211_.z, _e5063_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e5086_ = phi_1524_;
                                                            let _e5087_ = bitcast<u32>(_e5051_);
                                                            let _e5088_ = (_e5087_ & 2139095040u);
                                                            if (_e5088_ == 2139095040u) {
                                                                phi_1535_ = true;
                                                            } else {
                                                                phi_1535_ = (_e5088_ == 0u);
                                                            }
                                                            let _e5092_ = phi_1535_;
                                                            let _e5094_ = bitcast<f32>(select(_e5087_, 0u, _e5092_));
                                                            switch bitcast<i32>(_e4219_) {
                                                                case 0: {
                                                                    phi_1551_ = vec4<f32>(_e5094_, _e4209_.y, _e4209_.z, _e4209_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_1551_ = vec4<f32>(_e4209_.x, _e5094_, _e4209_.z, _e4209_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_1551_ = vec4<f32>(_e4209_.x, _e4209_.y, _e5094_, _e4209_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_1551_ = vec4<f32>(_e4209_.x, _e4209_.y, _e4209_.z, _e5094_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e5117_ = phi_1551_;
                                                            let _e5120_ = bitcast<u32>((_e4215_ - (_e4298_ * _e5051_)));
                                                            let _e5121_ = (_e5120_ & 2139095040u);
                                                            if (_e5121_ == 2139095040u) {
                                                                phi_1564_ = true;
                                                            } else {
                                                                phi_1564_ = (_e5121_ == 0u);
                                                            }
                                                            let _e5125_ = phi_1564_;
                                                            phi_1570_ = _e5117_;
                                                            phi_1571_ = _e5086_;
                                                            phi_1572_ = bitcast<f32>(select(_e5120_, 0u, _e5125_));
                                                        } else {
                                                            phi_1570_ = _e4209_;
                                                            phi_1571_ = _e4211_;
                                                            phi_1572_ = _e4215_;
                                                        }
                                                        let _e5129_ = phi_1570_;
                                                        let _e5131_ = phi_1571_;
                                                        let _e5133_ = phi_1572_;
                                                        phi_9637_ = _e4954_;
                                                        phi_2203_ = _e4197_;
                                                        phi_2204_ = _e4199_;
                                                        phi_2205_ = _e5045_;
                                                        phi_2206_ = _e5021_;
                                                        phi_2207_ = _e4205_;
                                                        phi_2208_ = _e4207_;
                                                        phi_2209_ = _e5129_;
                                                        phi_2210_ = _e5131_;
                                                        phi_2211_ = _e4213_;
                                                        phi_2212_ = _e5133_;
                                                    } else {
                                                        switch bitcast<i32>(_e4219_) {
                                                            case 0: {
                                                                phi_1583_ = _e4203_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1583_ = _e4203_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1583_ = _e4203_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1583_ = _e4203_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e4305_ = phi_1583_;
                                                        switch bitcast<i32>(_e4219_) {
                                                            case 0: {
                                                                phi_1594_ = _e4201_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1594_ = _e4201_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1594_ = _e4201_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1594_ = _e4201_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e4312_ = phi_1594_;
                                                        let _e4313_ = array<f32, 2>(_e4305_, _e4312_);
                                                        switch bitcast<i32>(_e4219_) {
                                                            case 0: {
                                                                phi_1606_ = _e4199_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1606_ = _e4199_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1606_ = _e4199_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1606_ = _e4199_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e4320_ = phi_1606_;
                                                        switch bitcast<i32>(_e4219_) {
                                                            case 0: {
                                                                phi_1617_ = _e4197_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1617_ = _e4197_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1617_ = _e4197_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1617_ = _e4197_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e4327_ = phi_1617_;
                                                        let _e4328_ = array<f32, 2>(_e4320_, _e4327_);
                                                        let _e4329_ = (_e96_ & 255u);
                                                        let _e4330_ = (_e4296_ + _e4296_);
                                                        let _e4331_ = (_e4297_ + _e4297_);
                                                        let _e4333_ = ((_e4295_ + _e4295_) - 1f);
                                                        let _e4334_ = -(_e4330_);
                                                        let _e4335_ = (1f - _e4331_);
                                                        if _e300_ {
                                                            phi_1630_ = (_e4330_ * _e4215_);
                                                        } else {
                                                            phi_1630_ = 0f;
                                                        }
                                                        let _e4338_ = phi_1630_;
                                                        if _e300_ {
                                                            phi_1635_ = (_e4331_ * _e4215_);
                                                        } else {
                                                            phi_1635_ = 0f;
                                                        }
                                                        let _e4341_ = phi_1635_;
                                                        if _e300_ {
                                                            phi_1640_ = (_e4330_ * _e4213_);
                                                        } else {
                                                            phi_1640_ = 0f;
                                                        }
                                                        let _e4344_ = phi_1640_;
                                                        if _e300_ {
                                                            phi_1645_ = (_e4331_ * _e4213_);
                                                        } else {
                                                            phi_1645_ = 0f;
                                                        }
                                                        let _e4347_ = phi_1645_;
                                                        let _e4348_ = (_e4329_ == 0u);
                                                        if _e4348_ {
                                                            if (_e306_ > 0u) {
                                                                phi_1670_ = (_e4347_ + ((_e4330_ * _e4320_) + (_e4335_ * _e4327_)));
                                                                phi_1671_ = (_e4344_ + ((_e4333_ * _e4320_) + (_e4334_ * _e4327_)));
                                                                phi_1672_ = (_e4341_ + ((_e4330_ * _e4305_) + (_e4335_ * _e4312_)));
                                                                phi_1673_ = (_e4338_ + ((_e4333_ * _e4305_) + (_e4334_ * _e4312_)));
                                                            } else {
                                                                phi_1670_ = _e4347_;
                                                                phi_1671_ = _e4344_;
                                                                phi_1672_ = _e4341_;
                                                                phi_1673_ = _e4338_;
                                                            }
                                                            let _e4367_ = phi_1670_;
                                                            let _e4369_ = phi_1671_;
                                                            let _e4371_ = phi_1672_;
                                                            let _e4373_ = phi_1673_;
                                                            phi_1674_ = _e4367_;
                                                            phi_1675_ = _e4369_;
                                                            phi_1676_ = _e4371_;
                                                            phi_1677_ = _e4373_;
                                                        } else {
                                                            phi_1674_ = _e4347_;
                                                            phi_1675_ = _e4344_;
                                                            phi_1676_ = _e4341_;
                                                            phi_1677_ = _e4338_;
                                                        }
                                                        let _e4375_ = phi_1674_;
                                                        let _e4377_ = phi_1675_;
                                                        let _e4379_ = phi_1676_;
                                                        let _e4381_ = phi_1677_;
                                                        let _e4382_ = (_e4329_ < 1024u);
                                                        if _e4382_ {
                                                        } else {
                                                            phi_9635_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4329_] = _e4381_;
                                                        let _e4384_ = (256u + _e4329_);
                                                        let _e4385_ = (_e4384_ < 1024u);
                                                        if _e4385_ {
                                                        } else {
                                                            phi_9635_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4384_] = _e4379_;
                                                        let _e4387_ = (512u + _e4329_);
                                                        let _e4388_ = (_e4387_ < 1024u);
                                                        if _e4388_ {
                                                        } else {
                                                            phi_9635_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4387_] = _e4377_;
                                                        let _e4390_ = (768u + _e4329_);
                                                        let _e4391_ = (_e4390_ < 1024u);
                                                        if _e4391_ {
                                                        } else {
                                                            phi_9635_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e4390_] = _e4375_;
                                                        workgroupBarrier();
                                                        phi_1706_ = _e4335_;
                                                        phi_1709_ = _e4330_;
                                                        phi_1711_ = _e4334_;
                                                        phi_1713_ = _e4333_;
                                                        phi_1715_ = 1u;
                                                        phi_1717_ = _e4375_;
                                                        phi_1719_ = _e4377_;
                                                        phi_1721_ = _e4379_;
                                                        phi_1723_ = _e4381_;
                                                        loop {
                                                            let _e4394_ = phi_1706_;
                                                            let _e4396_ = phi_1709_;
                                                            let _e4398_ = phi_1711_;
                                                            let _e4400_ = phi_1713_;
                                                            let _e4402_ = phi_1715_;
                                                            let _e4404_ = phi_1717_;
                                                            let _e4406_ = phi_1719_;
                                                            let _e4408_ = phi_1721_;
                                                            let _e4410_ = phi_1723_;
                                                            let _e4411_ = (_e4402_ < 256u);
                                                            if _e4411_ {
                                                                if (_e4329_ >= _e4402_) {
                                                                    let _e4414_ = ((_e4329_ - _e4402_) & 255u);
                                                                    if (_e4414_ < 1024u) {
                                                                    } else {
                                                                        phi_9564_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4417_ = scan_scratch[_e4414_];
                                                                    let _e4418_ = (256u + _e4414_);
                                                                    if (_e4418_ < 1024u) {
                                                                    } else {
                                                                        phi_9564_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4421_ = scan_scratch[_e4418_];
                                                                    let _e4422_ = (512u + _e4414_);
                                                                    if (_e4422_ < 1024u) {
                                                                    } else {
                                                                        phi_9564_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4425_ = scan_scratch[_e4422_];
                                                                    let _e4426_ = (768u + _e4414_);
                                                                    if (_e4426_ < 1024u) {
                                                                    } else {
                                                                        phi_9564_ = true;
                                                                        break;
                                                                    }
                                                                    let _e4429_ = scan_scratch[_e4426_];
                                                                    phi_1784_ = (((_e4396_ * _e4425_) + (_e4394_ * _e4429_)) + _e4404_);
                                                                    phi_1785_ = (((_e4400_ * _e4425_) + (_e4398_ * _e4429_)) + _e4406_);
                                                                    phi_1786_ = (((_e4396_ * _e4417_) + (_e4394_ * _e4421_)) + _e4408_);
                                                                    phi_1787_ = (((_e4400_ * _e4417_) + (_e4398_ * _e4421_)) + _e4410_);
                                                                } else {
                                                                    phi_1784_ = _e4404_;
                                                                    phi_1785_ = _e4406_;
                                                                    phi_1786_ = _e4408_;
                                                                    phi_1787_ = _e4410_;
                                                                }
                                                                let _e4447_ = phi_1784_;
                                                                let _e4449_ = phi_1785_;
                                                                let _e4451_ = phi_1786_;
                                                                let _e4453_ = phi_1787_;
                                                                workgroupBarrier();
                                                                if _e4382_ {
                                                                } else {
                                                                    phi_9564_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e4329_] = _e4453_;
                                                                if _e4385_ {
                                                                } else {
                                                                    phi_9564_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e4384_] = _e4451_;
                                                                if _e4388_ {
                                                                } else {
                                                                    phi_9564_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e4387_] = _e4449_;
                                                                if _e4391_ {
                                                                } else {
                                                                    phi_9564_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e4390_] = _e4447_;
                                                                let _e4457_ = (_e4400_ + _e4394_);
                                                                workgroupBarrier();
                                                                phi_1707_ = ((_e4396_ * _e4398_) + (_e4394_ * _e4394_));
                                                                phi_1710_ = (_e4396_ * _e4457_);
                                                                phi_1712_ = (_e4398_ * _e4457_);
                                                                phi_1714_ = ((_e4400_ * _e4400_) + (_e4398_ * _e4396_));
                                                                phi_1716_ = (_e4402_ << bitcast<u32>(1i));
                                                                phi_1718_ = _e4447_;
                                                                phi_1720_ = _e4449_;
                                                                phi_1722_ = _e4451_;
                                                                phi_1724_ = _e4453_;
                                                            } else {
                                                                phi_1707_ = f32();
                                                                phi_1710_ = f32();
                                                                phi_1712_ = f32();
                                                                phi_1714_ = f32();
                                                                phi_1716_ = u32();
                                                                phi_1718_ = f32();
                                                                phi_1720_ = f32();
                                                                phi_1722_ = f32();
                                                                phi_1724_ = f32();
                                                            }
                                                            let _e4466_ = phi_1707_;
                                                            let _e4468_ = phi_1710_;
                                                            let _e4470_ = phi_1712_;
                                                            let _e4472_ = phi_1714_;
                                                            let _e4474_ = phi_1716_;
                                                            let _e4476_ = phi_1718_;
                                                            let _e4478_ = phi_1720_;
                                                            let _e4480_ = phi_1722_;
                                                            let _e4482_ = phi_1724_;
                                                            phi_1706_ = _e4466_;
                                                            phi_1709_ = _e4468_;
                                                            phi_1711_ = _e4470_;
                                                            phi_1713_ = _e4472_;
                                                            phi_1715_ = _e4474_;
                                                            phi_1717_ = _e4476_;
                                                            phi_1719_ = _e4478_;
                                                            phi_1721_ = _e4480_;
                                                            phi_1723_ = _e4482_;
                                                            phi_9564_ = _e4195_;
                                                            if !(_e4411_) {
                                                                break;
                                                            }
                                                        }
                                                        let _e4485_ = phi_9564_;
                                                        phi_9635_ = _e4485_;
                                                        if _e4485_ {
                                                            break;
                                                        }
                                                        if _e4348_ {
                                                            phi_1867_ = _e4328_;
                                                            phi_1868_ = _e4313_;
                                                        } else {
                                                            let _e4487_ = ((_e4329_ - 1u) & 255u);
                                                            if (_e4487_ < 1024u) {
                                                            } else {
                                                                phi_9635_ = true;
                                                                break;
                                                            }
                                                            let _e4490_ = scan_scratch[_e4487_];
                                                            let _e4491_ = (256u + _e4487_);
                                                            if (_e4491_ < 1024u) {
                                                            } else {
                                                                phi_9635_ = true;
                                                                break;
                                                            }
                                                            let _e4494_ = scan_scratch[_e4491_];
                                                            let _e4496_ = (512u + _e4487_);
                                                            if (_e4496_ < 1024u) {
                                                            } else {
                                                                phi_9635_ = true;
                                                                break;
                                                            }
                                                            let _e4499_ = scan_scratch[_e4496_];
                                                            let _e4500_ = (768u + _e4487_);
                                                            if (_e4500_ < 1024u) {
                                                            } else {
                                                                phi_9635_ = true;
                                                                break;
                                                            }
                                                            let _e4503_ = scan_scratch[_e4500_];
                                                            phi_1867_ = array<f32, 2>(_e4499_, _e4503_);
                                                            phi_1868_ = array<f32, 2>(_e4490_, _e4494_);
                                                        }
                                                        let _e4506_ = phi_1867_;
                                                        let _e4508_ = phi_1868_;
                                                        if (_e306_ > 0u) {
                                                            if (_e306_ <= 256u) {
                                                                phi_1878_ = (_e306_ - 1u);
                                                            } else {
                                                                phi_1878_ = 255u;
                                                            }
                                                            let _e4513_ = phi_1878_;
                                                            if (_e4513_ < 1024u) {
                                                            } else {
                                                                phi_9635_ = true;
                                                                break;
                                                            }
                                                            let _e4516_ = scan_scratch[_e4513_];
                                                            let _e4517_ = bitcast<u32>(_e4516_);
                                                            let _e4518_ = (_e4517_ & 2139095040u);
                                                            if (_e4518_ == 2139095040u) {
                                                                phi_1896_ = true;
                                                            } else {
                                                                phi_1896_ = (_e4518_ == 0u);
                                                            }
                                                            let _e4522_ = phi_1896_;
                                                            let _e4525_ = (256u + _e4513_);
                                                            if (_e4525_ < 1024u) {
                                                            } else {
                                                                phi_9635_ = true;
                                                                break;
                                                            }
                                                            let _e4528_ = scan_scratch[_e4525_];
                                                            let _e4529_ = bitcast<u32>(_e4528_);
                                                            let _e4530_ = (_e4529_ & 2139095040u);
                                                            if (_e4530_ == 2139095040u) {
                                                                phi_1920_ = true;
                                                            } else {
                                                                phi_1920_ = (_e4530_ == 0u);
                                                            }
                                                            let _e4534_ = phi_1920_;
                                                            let _e4538_ = (512u + _e4513_);
                                                            if (_e4538_ < 1024u) {
                                                            } else {
                                                                phi_9635_ = true;
                                                                break;
                                                            }
                                                            let _e4541_ = scan_scratch[_e4538_];
                                                            let _e4542_ = bitcast<u32>(_e4541_);
                                                            let _e4543_ = (_e4542_ & 2139095040u);
                                                            if (_e4543_ == 2139095040u) {
                                                                phi_1945_ = true;
                                                            } else {
                                                                phi_1945_ = (_e4543_ == 0u);
                                                            }
                                                            let _e4547_ = phi_1945_;
                                                            let _e4550_ = (768u + _e4513_);
                                                            if (_e4550_ < 1024u) {
                                                            } else {
                                                                phi_9635_ = true;
                                                                break;
                                                            }
                                                            let _e4553_ = scan_scratch[_e4550_];
                                                            let _e4554_ = bitcast<u32>(_e4553_);
                                                            let _e4555_ = (_e4554_ & 2139095040u);
                                                            if (_e4555_ == 2139095040u) {
                                                                phi_1969_ = true;
                                                            } else {
                                                                phi_1969_ = (_e4555_ == 0u);
                                                            }
                                                            let _e4559_ = phi_1969_;
                                                            phi_1976_ = array<f32, 2>(bitcast<f32>(select(_e4542_, 0u, _e4547_)), bitcast<f32>(select(_e4554_, 0u, _e4559_)));
                                                            phi_1977_ = array<f32, 2>(bitcast<f32>(select(_e4517_, 0u, _e4522_)), bitcast<f32>(select(_e4529_, 0u, _e4534_)));
                                                        } else {
                                                            phi_1976_ = _e4328_;
                                                            phi_1977_ = _e4313_;
                                                        }
                                                        let _e4564_ = phi_1976_;
                                                        let _e4566_ = phi_1977_;
                                                        workgroupBarrier();
                                                        switch bitcast<i32>(_e4219_) {
                                                            case 0: {
                                                                phi_1989_ = vec4<f32>(_e4566_[0], _e4203_.y, _e4203_.z, _e4203_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_1989_ = vec4<f32>(_e4203_.x, _e4566_[0], _e4203_.z, _e4203_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_1989_ = vec4<f32>(_e4203_.x, _e4203_.y, _e4566_[0], _e4203_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_1989_ = vec4<f32>(_e4203_.x, _e4203_.y, _e4203_.z, _e4566_[0]);
                                                                break;
                                                            }
                                                        }
                                                        let _e4590_ = phi_1989_;
                                                        switch bitcast<i32>(_e4219_) {
                                                            case 0: {
                                                                phi_2001_ = vec4<f32>(_e4566_[1], _e4201_.y, _e4201_.z, _e4201_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_2001_ = vec4<f32>(_e4201_.x, _e4566_[1], _e4201_.z, _e4201_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_2001_ = vec4<f32>(_e4201_.x, _e4201_.y, _e4566_[1], _e4201_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_2001_ = vec4<f32>(_e4201_.x, _e4201_.y, _e4201_.z, _e4566_[1]);
                                                                break;
                                                            }
                                                        }
                                                        let _e4614_ = phi_2001_;
                                                        switch bitcast<i32>(_e4219_) {
                                                            case 0: {
                                                                phi_2013_ = vec4<f32>(_e4564_[0], _e4199_.y, _e4199_.z, _e4199_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_2013_ = vec4<f32>(_e4199_.x, _e4564_[0], _e4199_.z, _e4199_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_2013_ = vec4<f32>(_e4199_.x, _e4199_.y, _e4564_[0], _e4199_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_2013_ = vec4<f32>(_e4199_.x, _e4199_.y, _e4199_.z, _e4564_[0]);
                                                                break;
                                                            }
                                                        }
                                                        let _e4638_ = phi_2013_;
                                                        switch bitcast<i32>(_e4219_) {
                                                            case 0: {
                                                                phi_2025_ = vec4<f32>(_e4564_[1], _e4197_.y, _e4197_.z, _e4197_.w);
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_2025_ = vec4<f32>(_e4197_.x, _e4564_[1], _e4197_.z, _e4197_.w);
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_2025_ = vec4<f32>(_e4197_.x, _e4197_.y, _e4564_[1], _e4197_.w);
                                                                break;
                                                            }
                                                            default: {
                                                                phi_2025_ = vec4<f32>(_e4197_.x, _e4197_.y, _e4197_.z, _e4564_[1]);
                                                                break;
                                                            }
                                                        }
                                                        let _e4662_ = phi_2025_;
                                                        if _e300_ {
                                                            let _e4664_ = (_e4215_ - _e4508_[1]);
                                                            let _e4668_ = ((_e4295_ * _e4508_[0]) + (_e4296_ * _e4664_));
                                                            let _e4673_ = bitcast<u32>(((_e4508_[1] + (_e4296_ * _e4508_[0])) + (_e4297_ * _e4664_)));
                                                            let _e4674_ = (_e4673_ & 2139095040u);
                                                            if (_e4674_ == 2139095040u) {
                                                                phi_2051_ = true;
                                                            } else {
                                                                phi_2051_ = (_e4674_ == 0u);
                                                            }
                                                            let _e4678_ = phi_2051_;
                                                            let _e4680_ = bitcast<f32>(select(_e4673_, 0u, _e4678_));
                                                            switch bitcast<i32>(_e4219_) {
                                                                case 0: {
                                                                    phi_2067_ = vec4<f32>(_e4680_, _e4211_.y, _e4211_.z, _e4211_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_2067_ = vec4<f32>(_e4211_.x, _e4680_, _e4211_.z, _e4211_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_2067_ = vec4<f32>(_e4211_.x, _e4211_.y, _e4680_, _e4211_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_2067_ = vec4<f32>(_e4211_.x, _e4211_.y, _e4211_.z, _e4680_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e4703_ = phi_2067_;
                                                            let _e4704_ = bitcast<u32>(_e4668_);
                                                            let _e4705_ = (_e4704_ & 2139095040u);
                                                            if (_e4705_ == 2139095040u) {
                                                                phi_2078_ = true;
                                                            } else {
                                                                phi_2078_ = (_e4705_ == 0u);
                                                            }
                                                            let _e4709_ = phi_2078_;
                                                            let _e4711_ = bitcast<f32>(select(_e4704_, 0u, _e4709_));
                                                            switch bitcast<i32>(_e4219_) {
                                                                case 0: {
                                                                    phi_2094_ = vec4<f32>(_e4711_, _e4209_.y, _e4209_.z, _e4209_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_2094_ = vec4<f32>(_e4209_.x, _e4711_, _e4209_.z, _e4209_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_2094_ = vec4<f32>(_e4209_.x, _e4209_.y, _e4711_, _e4209_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_2094_ = vec4<f32>(_e4209_.x, _e4209_.y, _e4209_.z, _e4711_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e4734_ = phi_2094_;
                                                            let _e4737_ = bitcast<u32>((_e4215_ - (_e4298_ * _e4668_)));
                                                            let _e4738_ = (_e4737_ & 2139095040u);
                                                            if (_e4738_ == 2139095040u) {
                                                                phi_2107_ = true;
                                                            } else {
                                                                phi_2107_ = (_e4738_ == 0u);
                                                            }
                                                            let _e4742_ = phi_2107_;
                                                            let _e4746_ = (_e4213_ - _e4506_[1]);
                                                            let _e4750_ = ((_e4295_ * _e4506_[0]) + (_e4296_ * _e4746_));
                                                            let _e4755_ = bitcast<u32>(((_e4506_[1] + (_e4296_ * _e4506_[0])) + (_e4297_ * _e4746_)));
                                                            let _e4756_ = (_e4755_ & 2139095040u);
                                                            if (_e4756_ == 2139095040u) {
                                                                phi_2135_ = true;
                                                            } else {
                                                                phi_2135_ = (_e4756_ == 0u);
                                                            }
                                                            let _e4760_ = phi_2135_;
                                                            let _e4762_ = bitcast<f32>(select(_e4755_, 0u, _e4760_));
                                                            switch bitcast<i32>(_e4219_) {
                                                                case 0: {
                                                                    phi_2151_ = vec4<f32>(_e4762_, _e4207_.y, _e4207_.z, _e4207_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_2151_ = vec4<f32>(_e4207_.x, _e4762_, _e4207_.z, _e4207_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_2151_ = vec4<f32>(_e4207_.x, _e4207_.y, _e4762_, _e4207_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_2151_ = vec4<f32>(_e4207_.x, _e4207_.y, _e4207_.z, _e4762_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e4785_ = phi_2151_;
                                                            let _e4786_ = bitcast<u32>(_e4750_);
                                                            let _e4787_ = (_e4786_ & 2139095040u);
                                                            if (_e4787_ == 2139095040u) {
                                                                phi_2162_ = true;
                                                            } else {
                                                                phi_2162_ = (_e4787_ == 0u);
                                                            }
                                                            let _e4791_ = phi_2162_;
                                                            let _e4793_ = bitcast<f32>(select(_e4786_, 0u, _e4791_));
                                                            switch bitcast<i32>(_e4219_) {
                                                                case 0: {
                                                                    phi_2178_ = vec4<f32>(_e4793_, _e4205_.y, _e4205_.z, _e4205_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_2178_ = vec4<f32>(_e4205_.x, _e4793_, _e4205_.z, _e4205_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_2178_ = vec4<f32>(_e4205_.x, _e4205_.y, _e4793_, _e4205_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_2178_ = vec4<f32>(_e4205_.x, _e4205_.y, _e4205_.z, _e4793_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e4816_ = phi_2178_;
                                                            let _e4819_ = bitcast<u32>((_e4213_ - (_e4298_ * _e4750_)));
                                                            let _e4820_ = (_e4819_ & 2139095040u);
                                                            if (_e4820_ == 2139095040u) {
                                                                phi_2191_ = true;
                                                            } else {
                                                                phi_2191_ = (_e4820_ == 0u);
                                                            }
                                                            let _e4824_ = phi_2191_;
                                                            phi_2197_ = _e4816_;
                                                            phi_2198_ = _e4785_;
                                                            phi_2199_ = _e4734_;
                                                            phi_2200_ = _e4703_;
                                                            phi_2201_ = bitcast<f32>(select(_e4819_, 0u, _e4824_));
                                                            phi_2202_ = bitcast<f32>(select(_e4737_, 0u, _e4742_));
                                                        } else {
                                                            phi_2197_ = _e4205_;
                                                            phi_2198_ = _e4207_;
                                                            phi_2199_ = _e4209_;
                                                            phi_2200_ = _e4211_;
                                                            phi_2201_ = _e4213_;
                                                            phi_2202_ = _e4215_;
                                                        }
                                                        let _e4828_ = phi_2197_;
                                                        let _e4830_ = phi_2198_;
                                                        let _e4832_ = phi_2199_;
                                                        let _e4834_ = phi_2200_;
                                                        let _e4836_ = phi_2201_;
                                                        let _e4838_ = phi_2202_;
                                                        phi_9637_ = _e4485_;
                                                        phi_2203_ = _e4662_;
                                                        phi_2204_ = _e4638_;
                                                        phi_2205_ = _e4614_;
                                                        phi_2206_ = _e4590_;
                                                        phi_2207_ = _e4828_;
                                                        phi_2208_ = _e4830_;
                                                        phi_2209_ = _e4832_;
                                                        phi_2210_ = _e4834_;
                                                        phi_2211_ = _e4836_;
                                                        phi_2212_ = _e4838_;
                                                    }
                                                    let _e5135_ = phi_9637_;
                                                    let _e5137_ = phi_2203_;
                                                    let _e5139_ = phi_2204_;
                                                    let _e5141_ = phi_2205_;
                                                    let _e5143_ = phi_2206_;
                                                    let _e5145_ = phi_2207_;
                                                    let _e5147_ = phi_2208_;
                                                    let _e5149_ = phi_2209_;
                                                    let _e5151_ = phi_2210_;
                                                    let _e5153_ = phi_2211_;
                                                    let _e5155_ = phi_2212_;
                                                    phi_9636_ = _e5135_;
                                                    phi_905_ = _e5137_;
                                                    phi_908_ = _e5139_;
                                                    phi_910_ = _e5141_;
                                                    phi_912_ = _e5143_;
                                                    phi_914_ = _e5145_;
                                                    phi_916_ = _e5147_;
                                                    phi_918_ = _e5149_;
                                                    phi_920_ = _e5151_;
                                                    phi_922_ = _e5153_;
                                                    phi_924_ = _e5155_;
                                                    phi_926_ = (_e4217_ + 1u);
                                                } else {
                                                    phi_9636_ = _e4195_;
                                                    phi_905_ = vec4<f32>();
                                                    phi_908_ = vec4<f32>();
                                                    phi_910_ = vec4<f32>();
                                                    phi_912_ = vec4<f32>();
                                                    phi_914_ = vec4<f32>();
                                                    phi_916_ = vec4<f32>();
                                                    phi_918_ = vec4<f32>();
                                                    phi_920_ = vec4<f32>();
                                                    phi_922_ = f32();
                                                    phi_924_ = f32();
                                                    phi_926_ = u32();
                                                }
                                                let _e5158_ = phi_9636_;
                                                let _e5160_ = phi_905_;
                                                let _e5162_ = phi_908_;
                                                let _e5164_ = phi_910_;
                                                let _e5166_ = phi_912_;
                                                let _e5168_ = phi_914_;
                                                let _e5170_ = phi_916_;
                                                let _e5172_ = phi_918_;
                                                let _e5174_ = phi_920_;
                                                let _e5176_ = phi_922_;
                                                let _e5178_ = phi_924_;
                                                let _e5180_ = phi_926_;
                                                phi_9588_ = _e5158_;
                                                phi_904_ = _e5160_;
                                                phi_907_ = _e5162_;
                                                phi_909_ = _e5164_;
                                                phi_911_ = _e5166_;
                                                phi_913_ = _e5168_;
                                                phi_915_ = _e5170_;
                                                phi_917_ = _e5172_;
                                                phi_919_ = _e5174_;
                                                phi_921_ = _e5176_;
                                                phi_923_ = _e5178_;
                                                phi_925_ = _e5180_;
                                                phi_9635_ = _e5158_;
                                                if !(_e4218_) {
                                                    break;
                                                }
                                            }
                                            let _e5183_ = phi_9635_;
                                            phi_9688_ = _e5183_;
                                            if _e5183_ {
                                                break;
                                            }
                                            if _e300_ {
                                                let _e5184_ = (_e483_ * _e131_);
                                                let _e5185_ = (_e5184_ < _e92_);
                                                if _e5185_ {
                                                    if _e5185_ {
                                                    } else {
                                                        phi_9688_ = true;
                                                        break;
                                                    }
                                                    let _e5189_ = local_28_;
                                                    outputs.member[_e5184_] = _e5189_;
                                                }
                                                let _e5190_ = (_e5184_ + 1u);
                                                let _e5191_ = (_e5190_ < _e92_);
                                                if _e5191_ {
                                                    if _e5191_ {
                                                    } else {
                                                        phi_9688_ = true;
                                                        break;
                                                    }
                                                    let _e5195_ = local_29_;
                                                    outputs.member[_e5190_] = _e5195_;
                                                }
                                                if _e121_ {
                                                } else {
                                                    let _e5196_ = (_e5184_ + 2u);
                                                    let _e5197_ = (_e5196_ < _e92_);
                                                    if _e5197_ {
                                                        if _e5197_ {
                                                        } else {
                                                            phi_9688_ = true;
                                                            break;
                                                        }
                                                        let _e5201_ = local_30_;
                                                        outputs.member[_e5196_] = _e5201_;
                                                    }
                                                    let _e5202_ = (_e5184_ + 3u);
                                                    let _e5203_ = (_e5202_ < _e92_);
                                                    if _e5203_ {
                                                        if _e5203_ {
                                                        } else {
                                                            phi_9688_ = true;
                                                            break;
                                                        }
                                                        let _e5207_ = local_31_;
                                                        outputs.member[_e5202_] = _e5207_;
                                                    }
                                                }
                                                let _e5209_ = local_32_;
                                                let _e5211_ = local_33_;
                                                let _e5213_ = (_e483_ < _e94_);
                                                if _e5213_ {
                                                    if _e5213_ {
                                                    } else {
                                                        phi_9688_ = true;
                                                        break;
                                                    }
                                                    aux_outputs.member[_e483_] = vec4<f32>(_e5209_, _e5211_, 0f, 0f);
                                                }
                                            }
                                            phi_9690_ = _e5183_;
                                            let _e6137_ = local_50_;
                                            phi_8644_ = _e6137_;
                                            let _e6142_ = local_52_;
                                            phi_8645_ = _e6142_;
                                            let _e6147_ = local_54_;
                                            phi_8646_ = _e6147_;
                                            let _e6152_ = local_56_;
                                            phi_8647_ = _e6152_;
                                        } else {
                                            if _e300_ {
                                                if (_e128_ == 0u) {
                                                    let _e578_ = ((_e81_.z * _e107_) + _e299_);
                                                    let _e579_ = (_e578_ < _e84_);
                                                    if _e579_ {
                                                        if _e579_ {
                                                        } else {
                                                            phi_9688_ = true;
                                                            break;
                                                        }
                                                        let _e582_ = inputs.member[_e578_];
                                                        phi_2299_ = _e582_;
                                                    } else {
                                                        phi_2299_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e584_ = phi_2299_;
                                                    let _e587_ = bitcast<u32>(_e584_.x);
                                                    let _e588_ = (_e587_ & 2139095040u);
                                                    if (_e588_ == 2139095040u) {
                                                        phi_2312_ = true;
                                                    } else {
                                                        phi_2312_ = (_e588_ == 0u);
                                                    }
                                                    let _e592_ = phi_2312_;
                                                    let _e594_ = bitcast<f32>(select(_e587_, 0u, _e592_));
                                                    if _e121_ {
                                                        let _e706_ = bitcast<u32>((_e230_.x * _e594_));
                                                        let _e707_ = (_e706_ & 2139095040u);
                                                        if (_e707_ == 2139095040u) {
                                                            phi_2339_ = true;
                                                        } else {
                                                            phi_2339_ = (_e707_ == 0u);
                                                        }
                                                        let _e711_ = phi_2339_;
                                                        let _e714_ = bitcast<u32>((_e230_.y * _e594_));
                                                        let _e715_ = (_e714_ & 2139095040u);
                                                        if (_e715_ == 2139095040u) {
                                                            phi_2355_ = true;
                                                        } else {
                                                            phi_2355_ = (_e715_ == 0u);
                                                        }
                                                        let _e719_ = phi_2355_;
                                                        let _e722_ = bitcast<u32>((_e230_.z * _e594_));
                                                        let _e723_ = (_e722_ & 2139095040u);
                                                        if (_e723_ == 2139095040u) {
                                                            phi_2371_ = true;
                                                        } else {
                                                            phi_2371_ = (_e723_ == 0u);
                                                        }
                                                        let _e727_ = phi_2371_;
                                                        let _e730_ = bitcast<u32>((_e230_.w * _e594_));
                                                        let _e731_ = (_e730_ & 2139095040u);
                                                        if (_e731_ == 2139095040u) {
                                                            phi_2387_ = true;
                                                        } else {
                                                            phi_2387_ = (_e731_ == 0u);
                                                        }
                                                        let _e735_ = phi_2387_;
                                                        let _e738_ = vec4<f32>(bitcast<f32>(select(_e706_, 0u, _e711_)), bitcast<f32>(select(_e714_, 0u, _e719_)), bitcast<f32>(select(_e722_, 0u, _e727_)), bitcast<f32>(select(_e730_, 0u, _e735_)));
                                                        phi_2578_ = type_20_(_e738_, _e738_);
                                                    } else {
                                                        let _e595_ = bitcast<u32>(_e584_.y);
                                                        let _e596_ = (_e595_ & 2139095040u);
                                                        if (_e596_ == 2139095040u) {
                                                            phi_2405_ = true;
                                                        } else {
                                                            phi_2405_ = (_e596_ == 0u);
                                                        }
                                                        let _e600_ = phi_2405_;
                                                        let _e602_ = bitcast<f32>(select(_e595_, 0u, _e600_));
                                                        let _e604_ = (0.5f * (_e594_ + _e602_));
                                                        let _e606_ = (0.5f * (_e594_ - _e602_));
                                                        let _e608_ = (_e230_.x * _e604_);
                                                        let _e610_ = (_e230_.y * _e604_);
                                                        let _e612_ = (_e230_.z * _e604_);
                                                        let _e614_ = (_e230_.w * _e604_);
                                                        let _e616_ = (_e237_.x * _e606_);
                                                        let _e618_ = (_e237_.y * _e606_);
                                                        let _e620_ = (_e237_.z * _e606_);
                                                        let _e622_ = (_e237_.w * _e606_);
                                                        let _e627_ = bitcast<u32>((_e608_ + _e616_));
                                                        let _e628_ = (_e627_ & 2139095040u);
                                                        if (_e628_ == 2139095040u) {
                                                            phi_2445_ = true;
                                                        } else {
                                                            phi_2445_ = (_e628_ == 0u);
                                                        }
                                                        let _e632_ = phi_2445_;
                                                        let _e635_ = bitcast<u32>((_e610_ + _e618_));
                                                        let _e636_ = (_e635_ & 2139095040u);
                                                        if (_e636_ == 2139095040u) {
                                                            phi_2461_ = true;
                                                        } else {
                                                            phi_2461_ = (_e636_ == 0u);
                                                        }
                                                        let _e640_ = phi_2461_;
                                                        let _e643_ = bitcast<u32>((_e612_ + _e620_));
                                                        let _e644_ = (_e643_ & 2139095040u);
                                                        if (_e644_ == 2139095040u) {
                                                            phi_2477_ = true;
                                                        } else {
                                                            phi_2477_ = (_e644_ == 0u);
                                                        }
                                                        let _e648_ = phi_2477_;
                                                        let _e651_ = bitcast<u32>((_e614_ + _e622_));
                                                        let _e652_ = (_e651_ & 2139095040u);
                                                        if (_e652_ == 2139095040u) {
                                                            phi_2493_ = true;
                                                        } else {
                                                            phi_2493_ = (_e652_ == 0u);
                                                        }
                                                        let _e656_ = phi_2493_;
                                                        let _e664_ = bitcast<u32>((_e608_ - _e616_));
                                                        let _e665_ = (_e664_ & 2139095040u);
                                                        if (_e665_ == 2139095040u) {
                                                            phi_2522_ = true;
                                                        } else {
                                                            phi_2522_ = (_e665_ == 0u);
                                                        }
                                                        let _e669_ = phi_2522_;
                                                        let _e672_ = bitcast<u32>((_e610_ - _e618_));
                                                        let _e673_ = (_e672_ & 2139095040u);
                                                        if (_e673_ == 2139095040u) {
                                                            phi_2538_ = true;
                                                        } else {
                                                            phi_2538_ = (_e673_ == 0u);
                                                        }
                                                        let _e677_ = phi_2538_;
                                                        let _e680_ = bitcast<u32>((_e612_ - _e620_));
                                                        let _e681_ = (_e680_ & 2139095040u);
                                                        if (_e681_ == 2139095040u) {
                                                            phi_2554_ = true;
                                                        } else {
                                                            phi_2554_ = (_e681_ == 0u);
                                                        }
                                                        let _e685_ = phi_2554_;
                                                        let _e688_ = bitcast<u32>((_e614_ - _e622_));
                                                        let _e689_ = (_e688_ & 2139095040u);
                                                        if (_e689_ == 2139095040u) {
                                                            phi_2570_ = true;
                                                        } else {
                                                            phi_2570_ = (_e689_ == 0u);
                                                        }
                                                        let _e693_ = phi_2570_;
                                                        phi_2578_ = type_20_(vec4<f32>(bitcast<f32>(select(_e627_, 0u, _e632_)), bitcast<f32>(select(_e635_, 0u, _e640_)), bitcast<f32>(select(_e643_, 0u, _e648_)), bitcast<f32>(select(_e651_, 0u, _e656_))), vec4<f32>(bitcast<f32>(select(_e664_, 0u, _e669_)), bitcast<f32>(select(_e672_, 0u, _e677_)), bitcast<f32>(select(_e680_, 0u, _e685_)), bitcast<f32>(select(_e688_, 0u, _e693_))));
                                                    }
                                                    let _e741_ = phi_2578_;
                                                    phi_2748_ = _e741_;
                                                } else {
                                                    let _e486_ = (_e483_ * _e129_);
                                                    let _e487_ = (_e486_ < _e84_);
                                                    if _e487_ {
                                                        if _e487_ {
                                                        } else {
                                                            phi_9688_ = true;
                                                            break;
                                                        }
                                                        let _e490_ = inputs.member[_e486_];
                                                        phi_2591_ = _e490_;
                                                    } else {
                                                        phi_2591_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e492_ = phi_2591_;
                                                    let _e494_ = bitcast<u32>(_e492_.x);
                                                    let _e495_ = (_e494_ & 2139095040u);
                                                    if (_e495_ == 2139095040u) {
                                                        phi_2603_ = true;
                                                    } else {
                                                        phi_2603_ = (_e495_ == 0u);
                                                    }
                                                    let _e499_ = phi_2603_;
                                                    let _e503_ = bitcast<u32>(_e492_.y);
                                                    let _e504_ = (_e503_ & 2139095040u);
                                                    if (_e504_ == 2139095040u) {
                                                        phi_2620_ = true;
                                                    } else {
                                                        phi_2620_ = (_e504_ == 0u);
                                                    }
                                                    let _e508_ = phi_2620_;
                                                    let _e512_ = bitcast<u32>(_e492_.z);
                                                    let _e513_ = (_e512_ & 2139095040u);
                                                    if (_e513_ == 2139095040u) {
                                                        phi_2637_ = true;
                                                    } else {
                                                        phi_2637_ = (_e513_ == 0u);
                                                    }
                                                    let _e517_ = phi_2637_;
                                                    let _e521_ = bitcast<u32>(_e492_.w);
                                                    let _e522_ = (_e521_ & 2139095040u);
                                                    if (_e522_ == 2139095040u) {
                                                        phi_2654_ = true;
                                                    } else {
                                                        phi_2654_ = (_e522_ == 0u);
                                                    }
                                                    let _e526_ = phi_2654_;
                                                    if _e121_ {
                                                        phi_2746_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    } else {
                                                        let _e530_ = (_e486_ + 1u);
                                                        let _e531_ = (_e530_ < _e84_);
                                                        if _e531_ {
                                                            if _e531_ {
                                                            } else {
                                                                phi_9688_ = true;
                                                                break;
                                                            }
                                                            let _e534_ = inputs.member[_e530_];
                                                            phi_2676_ = _e534_;
                                                        } else {
                                                            phi_2676_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e536_ = phi_2676_;
                                                        let _e538_ = bitcast<u32>(_e536_.x);
                                                        let _e539_ = (_e538_ & 2139095040u);
                                                        if (_e539_ == 2139095040u) {
                                                            phi_2688_ = true;
                                                        } else {
                                                            phi_2688_ = (_e539_ == 0u);
                                                        }
                                                        let _e543_ = phi_2688_;
                                                        let _e547_ = bitcast<u32>(_e536_.y);
                                                        let _e548_ = (_e547_ & 2139095040u);
                                                        if (_e548_ == 2139095040u) {
                                                            phi_2705_ = true;
                                                        } else {
                                                            phi_2705_ = (_e548_ == 0u);
                                                        }
                                                        let _e552_ = phi_2705_;
                                                        let _e556_ = bitcast<u32>(_e536_.z);
                                                        let _e557_ = (_e556_ & 2139095040u);
                                                        if (_e557_ == 2139095040u) {
                                                            phi_2722_ = true;
                                                        } else {
                                                            phi_2722_ = (_e557_ == 0u);
                                                        }
                                                        let _e561_ = phi_2722_;
                                                        let _e565_ = bitcast<u32>(_e536_.w);
                                                        let _e566_ = (_e565_ & 2139095040u);
                                                        if (_e566_ == 2139095040u) {
                                                            phi_2739_ = true;
                                                        } else {
                                                            phi_2739_ = (_e566_ == 0u);
                                                        }
                                                        let _e570_ = phi_2739_;
                                                        phi_2746_ = vec4<f32>(bitcast<f32>(select(_e538_, 0u, _e543_)), bitcast<f32>(select(_e547_, 0u, _e552_)), bitcast<f32>(select(_e556_, 0u, _e561_)), bitcast<f32>(select(_e565_, 0u, _e570_)));
                                                    }
                                                    let _e575_ = phi_2746_;
                                                    phi_2748_ = type_20_(vec4<f32>(bitcast<f32>(select(_e494_, 0u, _e499_)), bitcast<f32>(select(_e503_, 0u, _e508_)), bitcast<f32>(select(_e512_, 0u, _e517_)), bitcast<f32>(select(_e521_, 0u, _e526_))), _e575_);
                                                }
                                                let _e743_ = phi_2748_;
                                                phi_2750_ = _e743_;
                                            } else {
                                                phi_2750_ = type_20_(vec4<f32>(0f, 0f, 0f, 0f), vec4<f32>(0f, 0f, 0f, 0f));
                                            }
                                            let _e745_ = phi_2750_;
                                            if _e300_ {
                                                if _e125_ {
                                                    let _e748_ = (_e483_ * _e131_);
                                                    if _e121_ {
                                                        let _e776_ = (_e748_ < _e86_);
                                                        if _e776_ {
                                                            if _e776_ {
                                                            } else {
                                                                phi_9688_ = true;
                                                                break;
                                                            }
                                                            let _e779_ = mod_inputs.member[_e748_];
                                                            phi_2774_ = _e779_;
                                                        } else {
                                                            phi_2774_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e781_ = phi_2774_;
                                                        let _e782_ = (_e748_ + 1u);
                                                        let _e783_ = (_e782_ < _e86_);
                                                        if _e783_ {
                                                            if _e783_ {
                                                            } else {
                                                                phi_9688_ = true;
                                                                break;
                                                            }
                                                            let _e786_ = mod_inputs.member[_e782_];
                                                            phi_2787_ = _e786_;
                                                        } else {
                                                            phi_2787_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e788_ = phi_2787_;
                                                        phi_2839_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        phi_2840_ = _e788_;
                                                        phi_2841_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        phi_2842_ = _e781_;
                                                    } else {
                                                        let _e749_ = (_e748_ < _e86_);
                                                        if _e749_ {
                                                            if _e749_ {
                                                            } else {
                                                                phi_9688_ = true;
                                                                break;
                                                            }
                                                            let _e752_ = mod_inputs.member[_e748_];
                                                            phi_2799_ = _e752_;
                                                        } else {
                                                            phi_2799_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e754_ = phi_2799_;
                                                        let _e755_ = (_e748_ + 1u);
                                                        let _e756_ = (_e755_ < _e86_);
                                                        if _e756_ {
                                                            if _e756_ {
                                                            } else {
                                                                phi_9688_ = true;
                                                                break;
                                                            }
                                                            let _e759_ = mod_inputs.member[_e755_];
                                                            phi_2812_ = _e759_;
                                                        } else {
                                                            phi_2812_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e761_ = phi_2812_;
                                                        let _e762_ = (_e748_ + 2u);
                                                        let _e763_ = (_e762_ < _e86_);
                                                        if _e763_ {
                                                            if _e763_ {
                                                            } else {
                                                                phi_9688_ = true;
                                                                break;
                                                            }
                                                            let _e766_ = mod_inputs.member[_e762_];
                                                            phi_2825_ = _e766_;
                                                        } else {
                                                            phi_2825_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e768_ = phi_2825_;
                                                        let _e769_ = (_e748_ + 3u);
                                                        let _e770_ = (_e769_ < _e86_);
                                                        if _e770_ {
                                                            if _e770_ {
                                                            } else {
                                                                phi_9688_ = true;
                                                                break;
                                                            }
                                                            let _e773_ = mod_inputs.member[_e769_];
                                                            phi_2838_ = _e773_;
                                                        } else {
                                                            phi_2838_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                        }
                                                        let _e775_ = phi_2838_;
                                                        phi_2839_ = _e775_;
                                                        phi_2840_ = _e768_;
                                                        phi_2841_ = _e761_;
                                                        phi_2842_ = _e754_;
                                                    }
                                                    let _e790_ = phi_2839_;
                                                    let _e792_ = phi_2840_;
                                                    let _e794_ = phi_2841_;
                                                    let _e796_ = phi_2842_;
                                                    phi_2843_ = _e790_;
                                                    phi_2844_ = _e792_;
                                                    phi_2845_ = _e794_;
                                                    phi_2846_ = _e796_;
                                                } else {
                                                    phi_2843_ = vec4<f32>();
                                                    phi_2844_ = vec4<f32>();
                                                    phi_2845_ = vec4<f32>();
                                                    phi_2846_ = vec4<f32>();
                                                }
                                                let _e798_ = phi_2843_;
                                                let _e800_ = phi_2844_;
                                                let _e802_ = phi_2845_;
                                                let _e804_ = phi_2846_;
                                                phi_2848_ = _e798_;
                                                phi_2849_ = _e800_;
                                                phi_2850_ = _e802_;
                                                phi_2851_ = _e804_;
                                                phi_2852_ = select(true, false, _e125_);
                                            } else {
                                                phi_2848_ = vec4<f32>();
                                                phi_2849_ = vec4<f32>();
                                                phi_2850_ = vec4<f32>();
                                                phi_2851_ = vec4<f32>();
                                                phi_2852_ = true;
                                            }
                                            let _e807_ = phi_2848_;
                                            let _e809_ = phi_2849_;
                                            let _e811_ = phi_2850_;
                                            let _e813_ = phi_2851_;
                                            let _e815_ = phi_2852_;
                                            let _e816_ = vec4(_e815_);
                                            let _e817_ = select(_e807_, vec4<f32>(0f, 0f, 0f, 0f), _e816_);
                                            let _e818_ = select(_e809_, vec4<f32>(0f, 0f, 0f, 0f), _e816_);
                                            let _e819_ = select(_e811_, vec4<f32>(0f, 0f, 0f, 0f), _e816_);
                                            let _e820_ = select(_e813_, vec4<f32>(0f, 0f, 0f, 0f), _e816_);
                                            phi_9097_ = _e286_;
                                            phi_2861_ = _e288_;
                                            phi_2864_ = _e290_;
                                            phi_2866_ = _e292_;
                                            phi_2868_ = _e294_;
                                            phi_2870_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_2872_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_2874_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_2876_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_2878_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_2880_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            phi_2882_ = 0u;
                                            loop {
                                                let _e822_ = phi_9097_;
                                                let _e824_ = phi_2861_;
                                                let _e826_ = phi_2864_;
                                                let _e828_ = phi_2866_;
                                                let _e830_ = phi_2868_;
                                                let _e832_ = phi_2870_;
                                                let _e834_ = phi_2872_;
                                                let _e836_ = phi_2874_;
                                                let _e838_ = phi_2876_;
                                                let _e840_ = phi_2878_;
                                                let _e842_ = phi_2880_;
                                                let _e844_ = phi_2882_;
                                                local = _e842_;
                                                local_1_ = _e842_;
                                                local_2_ = _e842_;
                                                local_3_ = _e842_;
                                                local_4_ = _e840_;
                                                local_5_ = _e840_;
                                                local_6_ = _e840_;
                                                local_7_ = _e840_;
                                                local_8_ = _e836_;
                                                local_9_ = _e836_;
                                                local_10_ = _e836_;
                                                local_11_ = _e836_;
                                                local_12_ = _e834_;
                                                local_13_ = _e834_;
                                                local_14_ = _e834_;
                                                local_15_ = _e834_;
                                                local_16_ = _e842_;
                                                local_17_ = _e840_;
                                                local_18_ = _e838_;
                                                local_19_ = _e836_;
                                                local_20_ = _e834_;
                                                local_21_ = _e832_;
                                                local_22_ = _e842_;
                                                local_23_ = _e840_;
                                                local_24_ = _e838_;
                                                local_25_ = _e836_;
                                                local_26_ = _e834_;
                                                local_27_ = _e832_;
                                                local_51_ = _e824_;
                                                local_53_ = _e826_;
                                                local_55_ = _e828_;
                                                local_57_ = _e830_;
                                                let _e845_ = (_e844_ < 4u);
                                                if _e845_ {
                                                    let _e846_ = (_e844_ & 3u);
                                                    switch bitcast<i32>(_e846_) {
                                                        case 0: {
                                                            phi_2900_ = _e138_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_2900_ = _e138_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_2900_ = _e138_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_2900_ = _e138_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e853_ = phi_2900_;
                                                    let _e854_ = bitcast<u32>(_e853_);
                                                    let _e855_ = (_e854_ & 2139095040u);
                                                    let _e856_ = (_e855_ == 2139095040u);
                                                    if _e856_ {
                                                        if ((_e854_ & 2147483647u) > 2139095040u) {
                                                            phi_2966_ = 0.00001f;
                                                        } else {
                                                            if ((_e854_ & 2147483648u) == 0u) {
                                                                phi_2965_ = 64f;
                                                            } else {
                                                                phi_2965_ = 0.00001f;
                                                            }
                                                            let _e873_ = phi_2965_;
                                                            phi_2966_ = _e873_;
                                                        }
                                                        let _e875_ = phi_2966_;
                                                        phi_3025_ = _e875_;
                                                    } else {
                                                        if (_e853_ < 0.00001f) {
                                                            phi_3024_ = 0.00001f;
                                                        } else {
                                                            if (_e853_ > 64f) {
                                                                phi_3023_ = 64f;
                                                            } else {
                                                                if _e856_ {
                                                                    phi_3017_ = true;
                                                                } else {
                                                                    phi_3017_ = (_e855_ == 0u);
                                                                }
                                                                let _e861_ = phi_3017_;
                                                                phi_3023_ = bitcast<f32>(select(_e854_, 0u, _e861_));
                                                            }
                                                            let _e865_ = phi_3023_;
                                                            phi_3024_ = _e865_;
                                                        }
                                                        let _e867_ = phi_3024_;
                                                        phi_3025_ = _e867_;
                                                    }
                                                    let _e877_ = phi_3025_;
                                                    switch bitcast<i32>(_e846_) {
                                                        case 0: {
                                                            phi_3036_ = _e145_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3036_ = _e145_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3036_ = _e145_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3036_ = _e145_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e884_ = phi_3036_;
                                                    let _e885_ = bitcast<u32>(_e884_);
                                                    let _e886_ = (_e885_ & 2139095040u);
                                                    let _e887_ = (_e886_ == 2139095040u);
                                                    if _e887_ {
                                                        if ((_e885_ & 2147483647u) > 2139095040u) {
                                                            phi_3102_ = 0f;
                                                        } else {
                                                            if ((_e885_ & 2147483648u) == 0u) {
                                                                phi_3101_ = 8f;
                                                            } else {
                                                                phi_3101_ = 0f;
                                                            }
                                                            let _e904_ = phi_3101_;
                                                            phi_3102_ = _e904_;
                                                        }
                                                        let _e906_ = phi_3102_;
                                                        phi_3161_ = _e906_;
                                                    } else {
                                                        if (_e884_ < 0f) {
                                                            phi_3160_ = 0f;
                                                        } else {
                                                            if (_e884_ > 8f) {
                                                                phi_3159_ = 8f;
                                                            } else {
                                                                if _e887_ {
                                                                    phi_3153_ = true;
                                                                } else {
                                                                    phi_3153_ = (_e886_ == 0u);
                                                                }
                                                                let _e892_ = phi_3153_;
                                                                phi_3159_ = bitcast<f32>(select(_e885_, 0u, _e892_));
                                                            }
                                                            let _e896_ = phi_3159_;
                                                            phi_3160_ = _e896_;
                                                        }
                                                        let _e898_ = phi_3160_;
                                                        phi_3161_ = _e898_;
                                                    }
                                                    let _e908_ = phi_3161_;
                                                    switch bitcast<i32>(_e846_) {
                                                        case 0: {
                                                            phi_3172_ = _e152_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3172_ = _e152_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3172_ = _e152_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3172_ = _e152_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e915_ = phi_3172_;
                                                    let _e916_ = bitcast<u32>(_e915_);
                                                    let _e917_ = (_e916_ & 2139095040u);
                                                    let _e918_ = (_e917_ == 2139095040u);
                                                    if _e918_ {
                                                        if ((_e916_ & 2147483647u) > 2139095040u) {
                                                            phi_3239_ = 0f;
                                                        } else {
                                                            if ((_e916_ & 2147483648u) == 0u) {
                                                                phi_3238_ = 5f;
                                                            } else {
                                                                phi_3238_ = -5f;
                                                            }
                                                            let _e935_ = phi_3238_;
                                                            phi_3239_ = _e935_;
                                                        }
                                                        let _e937_ = phi_3239_;
                                                        phi_3298_ = _e937_;
                                                    } else {
                                                        if (_e915_ < -5f) {
                                                            phi_3297_ = -5f;
                                                        } else {
                                                            if (_e915_ > 5f) {
                                                                phi_3296_ = 5f;
                                                            } else {
                                                                if _e918_ {
                                                                    phi_3290_ = true;
                                                                } else {
                                                                    phi_3290_ = (_e917_ == 0u);
                                                                }
                                                                let _e923_ = phi_3290_;
                                                                phi_3296_ = bitcast<f32>(select(_e916_, 0u, _e923_));
                                                            }
                                                            let _e927_ = phi_3296_;
                                                            phi_3297_ = _e927_;
                                                        }
                                                        let _e929_ = phi_3297_;
                                                        phi_3298_ = _e929_;
                                                    }
                                                    let _e939_ = phi_3298_;
                                                    switch bitcast<i32>(_e846_) {
                                                        case 0: {
                                                            phi_3309_ = _e159_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3309_ = _e159_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3309_ = _e159_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3309_ = _e159_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e946_ = phi_3309_;
                                                    let _e947_ = bitcast<u32>(_e946_);
                                                    let _e948_ = (_e947_ & 2139095040u);
                                                    let _e949_ = (_e948_ == 2139095040u);
                                                    if _e949_ {
                                                        if ((_e947_ & 2147483647u) > 2139095040u) {
                                                            phi_3376_ = 0f;
                                                        } else {
                                                            if ((_e947_ & 2147483648u) == 0u) {
                                                                phi_3375_ = 5f;
                                                            } else {
                                                                phi_3375_ = -5f;
                                                            }
                                                            let _e966_ = phi_3375_;
                                                            phi_3376_ = _e966_;
                                                        }
                                                        let _e968_ = phi_3376_;
                                                        phi_3435_ = _e968_;
                                                    } else {
                                                        if (_e946_ < -5f) {
                                                            phi_3434_ = -5f;
                                                        } else {
                                                            if (_e946_ > 5f) {
                                                                phi_3433_ = 5f;
                                                            } else {
                                                                if _e949_ {
                                                                    phi_3427_ = true;
                                                                } else {
                                                                    phi_3427_ = (_e948_ == 0u);
                                                                }
                                                                let _e954_ = phi_3427_;
                                                                phi_3433_ = bitcast<f32>(select(_e947_, 0u, _e954_));
                                                            }
                                                            let _e958_ = phi_3433_;
                                                            phi_3434_ = _e958_;
                                                        }
                                                        let _e960_ = phi_3434_;
                                                        phi_3435_ = _e960_;
                                                    }
                                                    let _e970_ = phi_3435_;
                                                    switch bitcast<i32>(_e846_) {
                                                        case 0: {
                                                            phi_3446_ = _e166_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3446_ = _e166_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3446_ = _e166_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3446_ = _e166_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e977_ = phi_3446_;
                                                    let _e978_ = bitcast<u32>(_e977_);
                                                    let _e979_ = (_e978_ & 2139095040u);
                                                    let _e980_ = (_e979_ == 2139095040u);
                                                    if _e980_ {
                                                        if ((_e978_ & 2147483647u) > 2139095040u) {
                                                            phi_3512_ = 0f;
                                                        } else {
                                                            if ((_e978_ & 2147483648u) == 0u) {
                                                                phi_3511_ = 16f;
                                                            } else {
                                                                phi_3511_ = 0f;
                                                            }
                                                            let _e997_ = phi_3511_;
                                                            phi_3512_ = _e997_;
                                                        }
                                                        let _e999_ = phi_3512_;
                                                        phi_3571_ = _e999_;
                                                    } else {
                                                        if (_e977_ < 0f) {
                                                            phi_3570_ = 0f;
                                                        } else {
                                                            if (_e977_ > 16f) {
                                                                phi_3569_ = 16f;
                                                            } else {
                                                                if _e980_ {
                                                                    phi_3563_ = true;
                                                                } else {
                                                                    phi_3563_ = (_e979_ == 0u);
                                                                }
                                                                let _e985_ = phi_3563_;
                                                                phi_3569_ = bitcast<f32>(select(_e978_, 0u, _e985_));
                                                            }
                                                            let _e989_ = phi_3569_;
                                                            phi_3570_ = _e989_;
                                                        }
                                                        let _e991_ = phi_3570_;
                                                        phi_3571_ = _e991_;
                                                    }
                                                    let _e1001_ = phi_3571_;
                                                    if _e300_ {
                                                        switch bitcast<i32>(_e846_) {
                                                            case 0: {
                                                                phi_3585_ = _e745_.member.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_3585_ = _e745_.member.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_3585_ = _e745_.member.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_3585_ = _e745_.member.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1008_ = phi_3585_;
                                                        let _e1009_ = bitcast<u32>(_e1008_);
                                                        let _e1010_ = (_e1009_ & 2139095040u);
                                                        if (_e1010_ == 2139095040u) {
                                                            phi_3596_ = true;
                                                        } else {
                                                            phi_3596_ = (_e1010_ == 0u);
                                                        }
                                                        let _e1014_ = phi_3596_;
                                                        phi_3602_ = bitcast<f32>(select(_e1009_, 0u, _e1014_));
                                                    } else {
                                                        phi_3602_ = 0f;
                                                    }
                                                    let _e1018_ = phi_3602_;
                                                    if _e300_ {
                                                        if _e121_ {
                                                            phi_3636_ = f32();
                                                        } else {
                                                            switch bitcast<i32>(_e846_) {
                                                                case 0: {
                                                                    phi_3619_ = _e745_.member_1_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_3619_ = _e745_.member_1_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_3619_ = _e745_.member_1_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_3619_ = _e745_.member_1_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e1025_ = phi_3619_;
                                                            let _e1026_ = bitcast<u32>(_e1025_);
                                                            let _e1027_ = (_e1026_ & 2139095040u);
                                                            if (_e1027_ == 2139095040u) {
                                                                phi_3630_ = true;
                                                            } else {
                                                                phi_3630_ = (_e1027_ == 0u);
                                                            }
                                                            let _e1031_ = phi_3630_;
                                                            phi_3636_ = bitcast<f32>(select(_e1026_, 0u, _e1031_));
                                                        }
                                                        let _e1035_ = phi_3636_;
                                                        phi_3637_ = _e1035_;
                                                    } else {
                                                        phi_3637_ = f32();
                                                    }
                                                    let _e1037_ = phi_3637_;
                                                    let _e1039_ = select(_e1037_, 0f, select(true, _e121_, _e300_));
                                                    if _e125_ {
                                                        if (_e939_ == 0f) {
                                                            let _e1041_ = (_e970_ == 0f);
                                                            if _e1041_ {
                                                                phi_3655_ = (_e1001_ == 0f);
                                                            } else {
                                                                phi_3655_ = bool();
                                                            }
                                                            let _e1044_ = phi_3655_;
                                                            phi_3657_ = _e1044_;
                                                            phi_3658_ = select(true, false, _e1041_);
                                                        } else {
                                                            phi_3657_ = bool();
                                                            phi_3658_ = true;
                                                        }
                                                        let _e1047_ = phi_3657_;
                                                        let _e1049_ = phi_3658_;
                                                        let _e1050_ = select(_e1047_, false, _e1049_);
                                                        if _e1050_ {
                                                            phi_9472_ = _e822_;
                                                            phi_6352_ = vec4<f32>();
                                                            phi_6353_ = vec4<f32>();
                                                            phi_6354_ = vec4<f32>();
                                                            phi_6355_ = vec4<f32>();
                                                            phi_6356_ = vec4<f32>();
                                                            phi_6357_ = vec4<f32>();
                                                            phi_6358_ = vec4<f32>();
                                                            phi_6359_ = vec4<f32>();
                                                            phi_6360_ = vec4<f32>();
                                                            phi_6361_ = vec4<f32>();
                                                        } else {
                                                            switch bitcast<i32>(_e846_) {
                                                                case 0: {
                                                                    phi_3676_ = _e820_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_3676_ = _e820_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_3676_ = _e820_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_3676_ = _e820_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e1057_ = phi_3676_;
                                                            switch bitcast<i32>(_e846_) {
                                                                case 0: {
                                                                    phi_3687_ = _e818_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_3687_ = _e818_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_3687_ = _e818_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_3687_ = _e818_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e1064_ = phi_3687_;
                                                            let _e1065_ = bitcast<u32>(_e1057_);
                                                            let _e1066_ = (_e1065_ & 2139095040u);
                                                            let _e1067_ = (_e1066_ == 2139095040u);
                                                            if _e1067_ {
                                                                if ((_e1065_ & 2147483647u) > 2139095040u) {
                                                                    phi_3754_ = 0f;
                                                                } else {
                                                                    if ((_e1065_ & 2147483648u) == 0u) {
                                                                        phi_3753_ = 64f;
                                                                    } else {
                                                                        phi_3753_ = -64f;
                                                                    }
                                                                    let _e1084_ = phi_3753_;
                                                                    phi_3754_ = _e1084_;
                                                                }
                                                                let _e1086_ = phi_3754_;
                                                                phi_3813_ = _e1086_;
                                                            } else {
                                                                if (_e1057_ < -64f) {
                                                                    phi_3812_ = -64f;
                                                                } else {
                                                                    if (_e1057_ > 64f) {
                                                                        phi_3811_ = 64f;
                                                                    } else {
                                                                        if _e1067_ {
                                                                            phi_3805_ = true;
                                                                        } else {
                                                                            phi_3805_ = (_e1066_ == 0u);
                                                                        }
                                                                        let _e1072_ = phi_3805_;
                                                                        phi_3811_ = bitcast<f32>(select(_e1065_, 0u, _e1072_));
                                                                    }
                                                                    let _e1076_ = phi_3811_;
                                                                    phi_3812_ = _e1076_;
                                                                }
                                                                let _e1078_ = phi_3812_;
                                                                phi_3813_ = _e1078_;
                                                            }
                                                            let _e1088_ = phi_3813_;
                                                            let _e1089_ = bitcast<u32>(_e1064_);
                                                            let _e1090_ = (_e1089_ & 2139095040u);
                                                            let _e1091_ = (_e1090_ == 2139095040u);
                                                            if _e1091_ {
                                                                if ((_e1089_ & 2147483647u) > 2139095040u) {
                                                                    phi_3880_ = 0f;
                                                                } else {
                                                                    if ((_e1089_ & 2147483648u) == 0u) {
                                                                        phi_3879_ = 64f;
                                                                    } else {
                                                                        phi_3879_ = -64f;
                                                                    }
                                                                    let _e1108_ = phi_3879_;
                                                                    phi_3880_ = _e1108_;
                                                                }
                                                                let _e1110_ = phi_3880_;
                                                                phi_3939_ = _e1110_;
                                                            } else {
                                                                if (_e1064_ < -64f) {
                                                                    phi_3938_ = -64f;
                                                                } else {
                                                                    if (_e1064_ > 64f) {
                                                                        phi_3937_ = 64f;
                                                                    } else {
                                                                        if _e1091_ {
                                                                            phi_3931_ = true;
                                                                        } else {
                                                                            phi_3931_ = (_e1090_ == 0u);
                                                                        }
                                                                        let _e1096_ = phi_3931_;
                                                                        phi_3937_ = bitcast<f32>(select(_e1089_, 0u, _e1096_));
                                                                    }
                                                                    let _e1100_ = phi_3937_;
                                                                    phi_3938_ = _e1100_;
                                                                }
                                                                let _e1102_ = phi_3938_;
                                                                phi_3939_ = _e1102_;
                                                            }
                                                            let _e1112_ = phi_3939_;
                                                            let _e1115_ = ((_e939_ * _e1088_) + (_e970_ * _e1112_));
                                                            let _e1117_ = select(-5f, _e1115_, (_e1115_ >= -5f));
                                                            let _e1119_ = select(5f, _e1117_, (_e1117_ <= 5f));
                                                            let _e1121_ = bitcast<u32>((_e1119_ + 12582912f));
                                                            let _e1125_ = (_e1119_ - f32((bitcast<i32>(_e1121_) - 1262485504i)));
                                                            let _e1141_ = (_e877_ * (bitcast<f32>(((_e1121_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e1125_)) * _e1125_)) * _e1125_)) * _e1125_)) * _e1125_))));
                                                            let _e1142_ = bitcast<u32>(_e1141_);
                                                            let _e1143_ = (_e1142_ & 2139095040u);
                                                            let _e1144_ = (_e1143_ == 2139095040u);
                                                            if _e1144_ {
                                                                if ((_e1142_ & 2147483647u) > 2139095040u) {
                                                                    phi_4047_ = 0.00001f;
                                                                } else {
                                                                    if ((_e1142_ & 2147483648u) == 0u) {
                                                                        phi_4046_ = 64f;
                                                                    } else {
                                                                        phi_4046_ = 0.00001f;
                                                                    }
                                                                    let _e1161_ = phi_4046_;
                                                                    phi_4047_ = _e1161_;
                                                                }
                                                                let _e1163_ = phi_4047_;
                                                                phi_4106_ = _e1163_;
                                                            } else {
                                                                if (_e1141_ < 0.00001f) {
                                                                    phi_4105_ = 0.00001f;
                                                                } else {
                                                                    if (_e1141_ > 64f) {
                                                                        phi_4104_ = 64f;
                                                                    } else {
                                                                        if _e1144_ {
                                                                            phi_4098_ = true;
                                                                        } else {
                                                                            phi_4098_ = (_e1143_ == 0u);
                                                                        }
                                                                        let _e1149_ = phi_4098_;
                                                                        phi_4104_ = bitcast<f32>(select(_e1142_, 0u, _e1149_));
                                                                    }
                                                                    let _e1153_ = phi_4104_;
                                                                    phi_4105_ = _e1153_;
                                                                }
                                                                let _e1155_ = phi_4105_;
                                                                phi_4106_ = _e1155_;
                                                            }
                                                            let _e1165_ = phi_4106_;
                                                            let _e1169_ = (_e908_ + (_e1001_ * select(0f, _e1088_, (_e1088_ > 0f))));
                                                            let _e1170_ = bitcast<u32>(_e1169_);
                                                            let _e1171_ = (_e1170_ & 2139095040u);
                                                            let _e1172_ = (_e1171_ == 2139095040u);
                                                            if _e1172_ {
                                                                if ((_e1170_ & 2147483647u) > 2139095040u) {
                                                                    phi_4183_ = 0f;
                                                                } else {
                                                                    if ((_e1170_ & 2147483648u) == 0u) {
                                                                        phi_4182_ = 64f;
                                                                    } else {
                                                                        phi_4182_ = 0f;
                                                                    }
                                                                    let _e1189_ = phi_4182_;
                                                                    phi_4183_ = _e1189_;
                                                                }
                                                                let _e1191_ = phi_4183_;
                                                                phi_4242_ = _e1191_;
                                                            } else {
                                                                if (_e1169_ < 0f) {
                                                                    phi_4241_ = 0f;
                                                                } else {
                                                                    if (_e1169_ > 64f) {
                                                                        phi_4240_ = 64f;
                                                                    } else {
                                                                        if _e1172_ {
                                                                            phi_4234_ = true;
                                                                        } else {
                                                                            phi_4234_ = (_e1171_ == 0u);
                                                                        }
                                                                        let _e1177_ = phi_4234_;
                                                                        phi_4240_ = bitcast<f32>(select(_e1170_, 0u, _e1177_));
                                                                    }
                                                                    let _e1181_ = phi_4240_;
                                                                    phi_4241_ = _e1181_;
                                                                }
                                                                let _e1183_ = phi_4241_;
                                                                phi_4242_ = _e1183_;
                                                            }
                                                            let _e1193_ = phi_4242_;
                                                            let _e1196_ = (1f + (_e1165_ * (_e1165_ + _e1193_)));
                                                            let _e1199_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1196_)));
                                                            let _e1203_ = (_e1199_ + (_e1199_ * (1f - (_e1196_ * _e1199_))));
                                                            let _e1207_ = (_e1203_ + (_e1203_ * (1f - (_e1196_ * _e1203_))));
                                                            let _e1208_ = (_e1165_ * _e1207_);
                                                            let _e1209_ = (_e1165_ * _e1208_);
                                                            if _e300_ {
                                                                let _e1210_ = (_e1208_ + _e1208_);
                                                                let _e1211_ = (_e1209_ + _e1209_);
                                                                phi_4272_ = type_16_(((_e1207_ + _e1207_) - 1f), -(_e1210_), _e1210_, (1f - _e1211_), (_e1210_ * _e1018_), (_e1211_ * _e1018_));
                                                            } else {
                                                                phi_4272_ = type_16_(1f, 0f, 0f, 1f, 0f, 0f);
                                                            }
                                                            let _e1220_ = phi_4272_;
                                                            switch bitcast<i32>(_e846_) {
                                                                case 0: {
                                                                    phi_4283_ = _e830_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_4283_ = _e830_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_4283_ = _e830_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_4283_ = _e830_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e1227_ = phi_4283_;
                                                            switch bitcast<i32>(_e846_) {
                                                                case 0: {
                                                                    phi_4294_ = _e828_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_4294_ = _e828_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_4294_ = _e828_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_4294_ = _e828_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e1234_ = phi_4294_;
                                                            let _e1236_ = (_e96_ & 255u);
                                                            let _e1238_ = (_e1236_ >> bitcast<u32>(1i));
                                                            let _e1240_ = ((_e1236_ & 1u) != 0u);
                                                            if _e1240_ {
                                                            } else {
                                                                let _e1241_ = (_e1238_ & 127u);
                                                                if (_e1241_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1241_] = _e1220_.member;
                                                                let _e1246_ = (128u + _e1241_);
                                                                if (_e1246_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1246_] = _e1220_.member_1_;
                                                                let _e1250_ = (256u + _e1241_);
                                                                if (_e1250_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1250_] = _e1220_.member_2_;
                                                                let _e1254_ = (384u + _e1241_);
                                                                if (_e1254_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1254_] = _e1220_.member_3_;
                                                                let _e1258_ = (512u + _e1241_);
                                                                if (_e1258_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1258_] = _e1220_.member_4_;
                                                                let _e1262_ = (640u + _e1241_);
                                                                if (_e1262_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1262_] = _e1220_.member_5_;
                                                            }
                                                            workgroupBarrier();
                                                            if _e1240_ {
                                                                let _e1265_ = (_e1238_ & 127u);
                                                                if (_e1265_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e1268_ = scan_scratch[_e1265_];
                                                                let _e1269_ = (128u + _e1265_);
                                                                if (_e1269_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e1272_ = scan_scratch[_e1269_];
                                                                let _e1273_ = (256u + _e1265_);
                                                                if (_e1273_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e1276_ = scan_scratch[_e1273_];
                                                                let _e1277_ = (384u + _e1265_);
                                                                if (_e1277_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e1280_ = scan_scratch[_e1277_];
                                                                let _e1281_ = (512u + _e1265_);
                                                                if (_e1281_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e1284_ = scan_scratch[_e1281_];
                                                                let _e1285_ = (640u + _e1265_);
                                                                if (_e1285_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e1288_ = scan_scratch[_e1285_];
                                                                phi_4440_ = type_16_(((_e1220_.member * _e1268_) + (_e1220_.member_1_ * _e1276_)), ((_e1220_.member * _e1272_) + (_e1220_.member_1_ * _e1280_)), ((_e1220_.member_2_ * _e1268_) + (_e1220_.member_3_ * _e1276_)), ((_e1220_.member_2_ * _e1272_) + (_e1220_.member_3_ * _e1280_)), (((_e1220_.member * _e1284_) + (_e1220_.member_1_ * _e1288_)) + _e1220_.member_4_), (((_e1220_.member_2_ * _e1284_) + (_e1220_.member_3_ * _e1288_)) + _e1220_.member_5_));
                                                                phi_4441_ = type_16_(_e1268_, _e1272_, _e1276_, _e1280_, _e1284_, _e1288_);
                                                            } else {
                                                                phi_4440_ = type_16_(1f, 0f, 0f, 1f, 0f, 0f);
                                                                phi_4441_ = type_16_(1f, 0f, 0f, 1f, 0f, 0f);
                                                            }
                                                            let _e1318_ = phi_4440_;
                                                            let _e1320_ = phi_4441_;
                                                            workgroupBarrier();
                                                            if _e1240_ {
                                                                let _e1321_ = (_e1238_ & 127u);
                                                                if (_e1321_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1321_] = _e1318_.member;
                                                                let _e1326_ = (128u + _e1321_);
                                                                if (_e1326_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1326_] = _e1318_.member_1_;
                                                                let _e1330_ = (256u + _e1321_);
                                                                if (_e1330_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1330_] = _e1318_.member_2_;
                                                                let _e1334_ = (384u + _e1321_);
                                                                if (_e1334_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1334_] = _e1318_.member_3_;
                                                                let _e1338_ = (512u + _e1321_);
                                                                if (_e1338_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1338_] = _e1318_.member_4_;
                                                                let _e1342_ = (640u + _e1321_);
                                                                if (_e1342_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                scan_scratch[_e1342_] = _e1318_.member_5_;
                                                            }
                                                            workgroupBarrier();
                                                            let _e1345_ = (_e1236_ < 128u);
                                                            if _e1345_ {
                                                                let _e1346_ = (_e1236_ & 127u);
                                                                if (_e1346_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e1349_ = scan_scratch[_e1346_];
                                                                let _e1350_ = (128u + _e1346_);
                                                                if (_e1350_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e1353_ = scan_scratch[_e1350_];
                                                                let _e1354_ = (256u + _e1346_);
                                                                if (_e1354_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e1357_ = scan_scratch[_e1354_];
                                                                let _e1358_ = (384u + _e1346_);
                                                                if (_e1358_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e1361_ = scan_scratch[_e1358_];
                                                                let _e1362_ = (512u + _e1346_);
                                                                if (_e1362_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e1365_ = scan_scratch[_e1362_];
                                                                let _e1366_ = (640u + _e1346_);
                                                                if (_e1366_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e1369_ = scan_scratch[_e1366_];
                                                                phi_4547_ = type_16_(_e1349_, _e1353_, _e1357_, _e1361_, _e1365_, _e1369_);
                                                            } else {
                                                                phi_4547_ = type_16_(1f, 0f, 0f, 1f, 0f, 0f);
                                                            }
                                                            let _e1372_ = phi_4547_;
                                                            phi_4549_ = 1u;
                                                            phi_4552_ = _e1372_;
                                                            loop {
                                                                let _e1374_ = phi_4549_;
                                                                let _e1376_ = phi_4552_;
                                                                let _e1377_ = (_e1374_ < 128u);
                                                                if _e1377_ {
                                                                    if _e1345_ {
                                                                        let _e1378_ = (_e1236_ >= _e1374_);
                                                                        if _e1378_ {
                                                                            let _e1380_ = ((_e1236_ - _e1374_) & 127u);
                                                                            if (_e1380_ < 1024u) {
                                                                            } else {
                                                                                phi_9027_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1383_ = scan_scratch[_e1380_];
                                                                            let _e1384_ = (128u + _e1380_);
                                                                            if (_e1384_ < 1024u) {
                                                                            } else {
                                                                                phi_9027_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1387_ = scan_scratch[_e1384_];
                                                                            let _e1388_ = (256u + _e1380_);
                                                                            if (_e1388_ < 1024u) {
                                                                            } else {
                                                                                phi_9027_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1391_ = scan_scratch[_e1388_];
                                                                            let _e1392_ = (384u + _e1380_);
                                                                            if (_e1392_ < 1024u) {
                                                                            } else {
                                                                                phi_9027_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1395_ = scan_scratch[_e1392_];
                                                                            let _e1396_ = (512u + _e1380_);
                                                                            if (_e1396_ < 1024u) {
                                                                            } else {
                                                                                phi_9027_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1399_ = scan_scratch[_e1396_];
                                                                            let _e1400_ = (640u + _e1380_);
                                                                            if (_e1400_ < 1024u) {
                                                                            } else {
                                                                                phi_9027_ = true;
                                                                                break;
                                                                            }
                                                                            let _e1403_ = scan_scratch[_e1400_];
                                                                            phi_4652_ = type_16_(((_e1376_.member * _e1383_) + (_e1376_.member_1_ * _e1391_)), ((_e1376_.member * _e1387_) + (_e1376_.member_1_ * _e1395_)), ((_e1376_.member_2_ * _e1383_) + (_e1376_.member_3_ * _e1391_)), ((_e1376_.member_2_ * _e1387_) + (_e1376_.member_3_ * _e1395_)), (((_e1376_.member * _e1399_) + (_e1376_.member_1_ * _e1403_)) + _e1376_.member_4_), (((_e1376_.member_2_ * _e1399_) + (_e1376_.member_3_ * _e1403_)) + _e1376_.member_5_));
                                                                        } else {
                                                                            phi_4652_ = type_16_();
                                                                        }
                                                                        let _e1432_ = phi_4652_;
                                                                        phi_4654_ = _e1432_;
                                                                        phi_4655_ = select(true, false, _e1378_);
                                                                    } else {
                                                                        phi_4654_ = type_16_();
                                                                        phi_4655_ = true;
                                                                    }
                                                                    let _e1435_ = phi_4654_;
                                                                    let _e1437_ = phi_4655_;
                                                                    if _e1437_ {
                                                                        phi_4659_ = _e1376_;
                                                                    } else {
                                                                        phi_4659_ = _e1435_;
                                                                    }
                                                                    let _e1439_ = phi_4659_;
                                                                    workgroupBarrier();
                                                                    if _e1345_ {
                                                                        let _e1440_ = (_e1236_ & 127u);
                                                                        if (_e1440_ < 1024u) {
                                                                        } else {
                                                                            phi_9027_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e1440_] = _e1439_.member;
                                                                        let _e1445_ = (128u + _e1440_);
                                                                        if (_e1445_ < 1024u) {
                                                                        } else {
                                                                            phi_9027_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e1445_] = _e1439_.member_1_;
                                                                        let _e1449_ = (256u + _e1440_);
                                                                        if (_e1449_ < 1024u) {
                                                                        } else {
                                                                            phi_9027_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e1449_] = _e1439_.member_2_;
                                                                        let _e1453_ = (384u + _e1440_);
                                                                        if (_e1453_ < 1024u) {
                                                                        } else {
                                                                            phi_9027_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e1453_] = _e1439_.member_3_;
                                                                        let _e1457_ = (512u + _e1440_);
                                                                        if (_e1457_ < 1024u) {
                                                                        } else {
                                                                            phi_9027_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e1457_] = _e1439_.member_4_;
                                                                        let _e1461_ = (640u + _e1440_);
                                                                        if (_e1461_ < 1024u) {
                                                                        } else {
                                                                            phi_9027_ = true;
                                                                            break;
                                                                        }
                                                                        scan_scratch[_e1461_] = _e1439_.member_5_;
                                                                        phi_4712_ = _e1439_;
                                                                    } else {
                                                                        phi_4712_ = _e1376_;
                                                                    }
                                                                    let _e1465_ = phi_4712_;
                                                                    workgroupBarrier();
                                                                    phi_4550_ = (_e1374_ << bitcast<u32>(1i));
                                                                    phi_4553_ = _e1465_;
                                                                } else {
                                                                    phi_4550_ = u32();
                                                                    phi_4553_ = type_16_();
                                                                }
                                                                let _e1469_ = phi_4550_;
                                                                let _e1471_ = phi_4553_;
                                                                phi_4549_ = _e1469_;
                                                                phi_4552_ = _e1471_;
                                                                phi_9027_ = _e822_;
                                                                if !(_e1377_) {
                                                                    break;
                                                                }
                                                            }
                                                            let _e1474_ = phi_9027_;
                                                            phi_9507_ = _e1474_;
                                                            if _e1474_ {
                                                                break;
                                                            }
                                                            let _e1475_ = (_e1238_ == 0u);
                                                            if _e1475_ {
                                                                phi_4776_ = array<f32, 2>(_e1227_, _e1234_);
                                                            } else {
                                                                let _e1477_ = ((_e1238_ - 1u) & 127u);
                                                                if (_e1477_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e1480_ = scan_scratch[_e1477_];
                                                                let _e1481_ = (128u + _e1477_);
                                                                if (_e1481_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e1484_ = scan_scratch[_e1481_];
                                                                let _e1485_ = (256u + _e1477_);
                                                                if (_e1485_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e1488_ = scan_scratch[_e1485_];
                                                                let _e1489_ = (384u + _e1477_);
                                                                if (_e1489_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e1492_ = scan_scratch[_e1489_];
                                                                let _e1493_ = (512u + _e1477_);
                                                                if (_e1493_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e1496_ = scan_scratch[_e1493_];
                                                                let _e1497_ = (640u + _e1477_);
                                                                if (_e1497_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e1500_ = scan_scratch[_e1497_];
                                                                phi_4776_ = array<f32, 2>((((_e1480_ * _e1227_) + (_e1484_ * _e1234_)) + _e1496_), (((_e1488_ * _e1227_) + (_e1492_ * _e1234_)) + _e1500_));
                                                            }
                                                            let _e1511_ = phi_4776_;
                                                            if _e1240_ {
                                                                phi_4799_ = array<f32, 2>((((_e1320_.member * _e1511_[0]) + (_e1320_.member_1_ * _e1511_[1])) + _e1320_.member_4_), (((_e1320_.member_2_ * _e1511_[0]) + (_e1320_.member_3_ * _e1511_[1])) + _e1320_.member_5_));
                                                            } else {
                                                                phi_4799_ = _e1511_;
                                                            }
                                                            let _e1530_ = phi_4799_;
                                                            workgroupBarrier();
                                                            let _e1531_ = (_e306_ == 0u);
                                                            if _e1531_ {
                                                                phi_4810_ = 0u;
                                                            } else {
                                                                if (_e306_ <= 256u) {
                                                                    phi_4809_ = (_e306_ - 1u);
                                                                } else {
                                                                    phi_4809_ = 255u;
                                                                }
                                                                let _e1535_ = phi_4809_;
                                                                phi_4810_ = _e1535_;
                                                            }
                                                            let _e1537_ = phi_4810_;
                                                            if _e1531_ {
                                                                if (_e1236_ == 0u) {
                                                                    scan_scratch[0] = _e1227_;
                                                                    scan_scratch[1] = _e1234_;
                                                                }
                                                            } else {
                                                                if (_e1236_ == _e1537_) {
                                                                    let _e1555_ = bitcast<u32>((((_e1220_.member * _e1530_[0]) + (_e1220_.member_1_ * _e1530_[1])) + _e1220_.member_4_));
                                                                    let _e1556_ = (_e1555_ & 2139095040u);
                                                                    if (_e1556_ == 2139095040u) {
                                                                        phi_4853_ = true;
                                                                    } else {
                                                                        phi_4853_ = (_e1556_ == 0u);
                                                                    }
                                                                    let _e1560_ = phi_4853_;
                                                                    scan_scratch[0] = bitcast<f32>(select(_e1555_, 0u, _e1560_));
                                                                    let _e1564_ = bitcast<u32>((((_e1220_.member_2_ * _e1530_[0]) + (_e1220_.member_3_ * _e1530_[1])) + _e1220_.member_5_));
                                                                    let _e1565_ = (_e1564_ & 2139095040u);
                                                                    if (_e1565_ == 2139095040u) {
                                                                        phi_4870_ = true;
                                                                    } else {
                                                                        phi_4870_ = (_e1565_ == 0u);
                                                                    }
                                                                    let _e1569_ = phi_4870_;
                                                                    scan_scratch[1] = bitcast<f32>(select(_e1564_, 0u, _e1569_));
                                                                }
                                                            }
                                                            workgroupBarrier();
                                                            let _e1577_ = scan_scratch[0];
                                                            let _e1579_ = scan_scratch[1];
                                                            workgroupBarrier();
                                                            switch bitcast<i32>(_e846_) {
                                                                case 0: {
                                                                    phi_4891_ = vec4<f32>(_e1577_, _e830_.y, _e830_.z, _e830_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_4891_ = vec4<f32>(_e830_.x, _e1577_, _e830_.z, _e830_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_4891_ = vec4<f32>(_e830_.x, _e830_.y, _e1577_, _e830_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_4891_ = vec4<f32>(_e830_.x, _e830_.y, _e830_.z, _e1577_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e1602_ = phi_4891_;
                                                            switch bitcast<i32>(_e846_) {
                                                                case 0: {
                                                                    phi_4902_ = vec4<f32>(_e1579_, _e828_.y, _e828_.z, _e828_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_4902_ = vec4<f32>(_e828_.x, _e1579_, _e828_.z, _e828_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_4902_ = vec4<f32>(_e828_.x, _e828_.y, _e1579_, _e828_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_4902_ = vec4<f32>(_e828_.x, _e828_.y, _e828_.z, _e1579_);
                                                                    break;
                                                                }
                                                            }
                                                            let _e1625_ = phi_4902_;
                                                            if _e300_ {
                                                                let _e1627_ = (_e1018_ - _e1530_[1]);
                                                                let _e1631_ = ((_e1207_ * _e1530_[0]) + (_e1208_ * _e1627_));
                                                                let _e1635_ = ((_e1530_[1] + (_e1208_ * _e1530_[0])) + (_e1209_ * _e1627_));
                                                                let _e1639_ = bitcast<u32>(_e1635_);
                                                                let _e1640_ = (_e1639_ & 2139095040u);
                                                                if (_e1640_ == 2139095040u) {
                                                                    phi_4931_ = true;
                                                                } else {
                                                                    phi_4931_ = (_e1640_ == 0u);
                                                                }
                                                                let _e1644_ = phi_4931_;
                                                                let _e1646_ = bitcast<f32>(select(_e1639_, 0u, _e1644_));
                                                                switch bitcast<i32>(_e846_) {
                                                                    case 0: {
                                                                        phi_4947_ = vec4<f32>(_e1646_, _e842_.y, _e842_.z, _e842_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_4947_ = vec4<f32>(_e842_.x, _e1646_, _e842_.z, _e842_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_4947_ = vec4<f32>(_e842_.x, _e842_.y, _e1646_, _e842_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_4947_ = vec4<f32>(_e842_.x, _e842_.y, _e842_.z, _e1646_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e1669_ = phi_4947_;
                                                                let _e1670_ = bitcast<u32>(_e1631_);
                                                                let _e1671_ = (_e1670_ & 2139095040u);
                                                                if (_e1671_ == 2139095040u) {
                                                                    phi_4958_ = true;
                                                                } else {
                                                                    phi_4958_ = (_e1671_ == 0u);
                                                                }
                                                                let _e1675_ = phi_4958_;
                                                                let _e1677_ = bitcast<f32>(select(_e1670_, 0u, _e1675_));
                                                                switch bitcast<i32>(_e846_) {
                                                                    case 0: {
                                                                        phi_4974_ = vec4<f32>(_e1677_, _e840_.y, _e840_.z, _e840_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_4974_ = vec4<f32>(_e840_.x, _e1677_, _e840_.z, _e840_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_4974_ = vec4<f32>(_e840_.x, _e840_.y, _e1677_, _e840_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_4974_ = vec4<f32>(_e840_.x, _e840_.y, _e840_.z, _e1677_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e1700_ = phi_4974_;
                                                                let _e1701_ = bitcast<u32>(((_e1018_ - (_e1193_ * _e1631_)) - _e1635_));
                                                                let _e1702_ = (_e1701_ & 2139095040u);
                                                                if (_e1702_ == 2139095040u) {
                                                                    phi_4985_ = true;
                                                                } else {
                                                                    phi_4985_ = (_e1702_ == 0u);
                                                                }
                                                                let _e1706_ = phi_4985_;
                                                                let _e1708_ = bitcast<f32>(select(_e1701_, 0u, _e1706_));
                                                                switch bitcast<i32>(_e846_) {
                                                                    case 0: {
                                                                        phi_5001_ = vec4<f32>(_e1708_, _e838_.y, _e838_.z, _e838_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_5001_ = vec4<f32>(_e838_.x, _e1708_, _e838_.z, _e838_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_5001_ = vec4<f32>(_e838_.x, _e838_.y, _e1708_, _e838_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_5001_ = vec4<f32>(_e838_.x, _e838_.y, _e838_.z, _e1708_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e1731_ = phi_5001_;
                                                                phi_5002_ = _e1731_;
                                                                phi_5003_ = _e1700_;
                                                                phi_5004_ = _e1669_;
                                                            } else {
                                                                phi_5002_ = _e838_;
                                                                phi_5003_ = _e840_;
                                                                phi_5004_ = _e842_;
                                                            }
                                                            let _e1733_ = phi_5002_;
                                                            let _e1735_ = phi_5003_;
                                                            let _e1737_ = phi_5004_;
                                                            if _e121_ {
                                                                phi_9473_ = _e1474_;
                                                                phi_6347_ = _e824_;
                                                                phi_6348_ = _e826_;
                                                                phi_6349_ = _e832_;
                                                                phi_6350_ = _e834_;
                                                                phi_6351_ = _e836_;
                                                            } else {
                                                                switch bitcast<i32>(_e846_) {
                                                                    case 0: {
                                                                        phi_5018_ = _e819_.x;
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_5018_ = _e819_.y;
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_5018_ = _e819_.z;
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_5018_ = _e819_.w;
                                                                        break;
                                                                    }
                                                                }
                                                                let _e1744_ = phi_5018_;
                                                                switch bitcast<i32>(_e846_) {
                                                                    case 0: {
                                                                        phi_5029_ = _e817_.x;
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_5029_ = _e817_.y;
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_5029_ = _e817_.z;
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_5029_ = _e817_.w;
                                                                        break;
                                                                    }
                                                                }
                                                                let _e1751_ = phi_5029_;
                                                                let _e1752_ = bitcast<u32>(_e1744_);
                                                                let _e1753_ = (_e1752_ & 2139095040u);
                                                                let _e1754_ = (_e1753_ == 2139095040u);
                                                                if _e1754_ {
                                                                    if ((_e1752_ & 2147483647u) > 2139095040u) {
                                                                        phi_5096_ = 0f;
                                                                    } else {
                                                                        if ((_e1752_ & 2147483648u) == 0u) {
                                                                            phi_5095_ = 64f;
                                                                        } else {
                                                                            phi_5095_ = -64f;
                                                                        }
                                                                        let _e1771_ = phi_5095_;
                                                                        phi_5096_ = _e1771_;
                                                                    }
                                                                    let _e1773_ = phi_5096_;
                                                                    phi_5155_ = _e1773_;
                                                                } else {
                                                                    if (_e1744_ < -64f) {
                                                                        phi_5154_ = -64f;
                                                                    } else {
                                                                        if (_e1744_ > 64f) {
                                                                            phi_5153_ = 64f;
                                                                        } else {
                                                                            if _e1754_ {
                                                                                phi_5147_ = true;
                                                                            } else {
                                                                                phi_5147_ = (_e1753_ == 0u);
                                                                            }
                                                                            let _e1759_ = phi_5147_;
                                                                            phi_5153_ = bitcast<f32>(select(_e1752_, 0u, _e1759_));
                                                                        }
                                                                        let _e1763_ = phi_5153_;
                                                                        phi_5154_ = _e1763_;
                                                                    }
                                                                    let _e1765_ = phi_5154_;
                                                                    phi_5155_ = _e1765_;
                                                                }
                                                                let _e1775_ = phi_5155_;
                                                                let _e1776_ = bitcast<u32>(_e1751_);
                                                                let _e1777_ = (_e1776_ & 2139095040u);
                                                                let _e1778_ = (_e1777_ == 2139095040u);
                                                                if _e1778_ {
                                                                    if ((_e1776_ & 2147483647u) > 2139095040u) {
                                                                        phi_5222_ = 0f;
                                                                    } else {
                                                                        if ((_e1776_ & 2147483648u) == 0u) {
                                                                            phi_5221_ = 64f;
                                                                        } else {
                                                                            phi_5221_ = -64f;
                                                                        }
                                                                        let _e1795_ = phi_5221_;
                                                                        phi_5222_ = _e1795_;
                                                                    }
                                                                    let _e1797_ = phi_5222_;
                                                                    phi_5281_ = _e1797_;
                                                                } else {
                                                                    if (_e1751_ < -64f) {
                                                                        phi_5280_ = -64f;
                                                                    } else {
                                                                        if (_e1751_ > 64f) {
                                                                            phi_5279_ = 64f;
                                                                        } else {
                                                                            if _e1778_ {
                                                                                phi_5273_ = true;
                                                                            } else {
                                                                                phi_5273_ = (_e1777_ == 0u);
                                                                            }
                                                                            let _e1783_ = phi_5273_;
                                                                            phi_5279_ = bitcast<f32>(select(_e1776_, 0u, _e1783_));
                                                                        }
                                                                        let _e1787_ = phi_5279_;
                                                                        phi_5280_ = _e1787_;
                                                                    }
                                                                    let _e1789_ = phi_5280_;
                                                                    phi_5281_ = _e1789_;
                                                                }
                                                                let _e1799_ = phi_5281_;
                                                                let _e1802_ = ((_e939_ * _e1775_) + (_e970_ * _e1799_));
                                                                let _e1804_ = select(-5f, _e1802_, (_e1802_ >= -5f));
                                                                let _e1806_ = select(5f, _e1804_, (_e1804_ <= 5f));
                                                                let _e1808_ = bitcast<u32>((_e1806_ + 12582912f));
                                                                let _e1812_ = (_e1806_ - f32((bitcast<i32>(_e1808_) - 1262485504i)));
                                                                let _e1828_ = (_e877_ * (bitcast<f32>(((_e1808_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e1812_)) * _e1812_)) * _e1812_)) * _e1812_)) * _e1812_))));
                                                                let _e1829_ = bitcast<u32>(_e1828_);
                                                                let _e1830_ = (_e1829_ & 2139095040u);
                                                                let _e1831_ = (_e1830_ == 2139095040u);
                                                                if _e1831_ {
                                                                    if ((_e1829_ & 2147483647u) > 2139095040u) {
                                                                        phi_5389_ = 0.00001f;
                                                                    } else {
                                                                        if ((_e1829_ & 2147483648u) == 0u) {
                                                                            phi_5388_ = 64f;
                                                                        } else {
                                                                            phi_5388_ = 0.00001f;
                                                                        }
                                                                        let _e1848_ = phi_5388_;
                                                                        phi_5389_ = _e1848_;
                                                                    }
                                                                    let _e1850_ = phi_5389_;
                                                                    phi_5448_ = _e1850_;
                                                                } else {
                                                                    if (_e1828_ < 0.00001f) {
                                                                        phi_5447_ = 0.00001f;
                                                                    } else {
                                                                        if (_e1828_ > 64f) {
                                                                            phi_5446_ = 64f;
                                                                        } else {
                                                                            if _e1831_ {
                                                                                phi_5440_ = true;
                                                                            } else {
                                                                                phi_5440_ = (_e1830_ == 0u);
                                                                            }
                                                                            let _e1836_ = phi_5440_;
                                                                            phi_5446_ = bitcast<f32>(select(_e1829_, 0u, _e1836_));
                                                                        }
                                                                        let _e1840_ = phi_5446_;
                                                                        phi_5447_ = _e1840_;
                                                                    }
                                                                    let _e1842_ = phi_5447_;
                                                                    phi_5448_ = _e1842_;
                                                                }
                                                                let _e1852_ = phi_5448_;
                                                                let _e1856_ = (_e908_ + (_e1001_ * select(0f, _e1775_, (_e1775_ > 0f))));
                                                                let _e1857_ = bitcast<u32>(_e1856_);
                                                                let _e1858_ = (_e1857_ & 2139095040u);
                                                                let _e1859_ = (_e1858_ == 2139095040u);
                                                                if _e1859_ {
                                                                    if ((_e1857_ & 2147483647u) > 2139095040u) {
                                                                        phi_5525_ = 0f;
                                                                    } else {
                                                                        if ((_e1857_ & 2147483648u) == 0u) {
                                                                            phi_5524_ = 64f;
                                                                        } else {
                                                                            phi_5524_ = 0f;
                                                                        }
                                                                        let _e1876_ = phi_5524_;
                                                                        phi_5525_ = _e1876_;
                                                                    }
                                                                    let _e1878_ = phi_5525_;
                                                                    phi_5584_ = _e1878_;
                                                                } else {
                                                                    if (_e1856_ < 0f) {
                                                                        phi_5583_ = 0f;
                                                                    } else {
                                                                        if (_e1856_ > 64f) {
                                                                            phi_5582_ = 64f;
                                                                        } else {
                                                                            if _e1859_ {
                                                                                phi_5576_ = true;
                                                                            } else {
                                                                                phi_5576_ = (_e1858_ == 0u);
                                                                            }
                                                                            let _e1864_ = phi_5576_;
                                                                            phi_5582_ = bitcast<f32>(select(_e1857_, 0u, _e1864_));
                                                                        }
                                                                        let _e1868_ = phi_5582_;
                                                                        phi_5583_ = _e1868_;
                                                                    }
                                                                    let _e1870_ = phi_5583_;
                                                                    phi_5584_ = _e1870_;
                                                                }
                                                                let _e1880_ = phi_5584_;
                                                                let _e1883_ = (1f + (_e1852_ * (_e1852_ + _e1880_)));
                                                                let _e1886_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1883_)));
                                                                let _e1890_ = (_e1886_ + (_e1886_ * (1f - (_e1883_ * _e1886_))));
                                                                let _e1894_ = (_e1890_ + (_e1890_ * (1f - (_e1883_ * _e1890_))));
                                                                let _e1895_ = (_e1852_ * _e1894_);
                                                                let _e1896_ = (_e1852_ * _e1895_);
                                                                if _e300_ {
                                                                    let _e1897_ = (_e1895_ + _e1895_);
                                                                    let _e1898_ = (_e1896_ + _e1896_);
                                                                    phi_5614_ = type_16_(((_e1894_ + _e1894_) - 1f), -(_e1897_), _e1897_, (1f - _e1898_), (_e1897_ * _e1039_), (_e1898_ * _e1039_));
                                                                } else {
                                                                    phi_5614_ = type_16_(1f, 0f, 0f, 1f, 0f, 0f);
                                                                }
                                                                let _e1907_ = phi_5614_;
                                                                switch bitcast<i32>(_e846_) {
                                                                    case 0: {
                                                                        phi_5625_ = _e826_.x;
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_5625_ = _e826_.y;
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_5625_ = _e826_.z;
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_5625_ = _e826_.w;
                                                                        break;
                                                                    }
                                                                }
                                                                let _e1914_ = phi_5625_;
                                                                switch bitcast<i32>(_e846_) {
                                                                    case 0: {
                                                                        phi_5636_ = _e824_.x;
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_5636_ = _e824_.y;
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_5636_ = _e824_.z;
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_5636_ = _e824_.w;
                                                                        break;
                                                                    }
                                                                }
                                                                let _e1921_ = phi_5636_;
                                                                if _e1240_ {
                                                                } else {
                                                                    let _e1923_ = (_e1238_ & 127u);
                                                                    if (_e1923_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e1923_] = _e1907_.member;
                                                                    let _e1928_ = (128u + _e1923_);
                                                                    if (_e1928_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e1928_] = _e1907_.member_1_;
                                                                    let _e1932_ = (256u + _e1923_);
                                                                    if (_e1932_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e1932_] = _e1907_.member_2_;
                                                                    let _e1936_ = (384u + _e1923_);
                                                                    if (_e1936_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e1936_] = _e1907_.member_3_;
                                                                    let _e1940_ = (512u + _e1923_);
                                                                    if (_e1940_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e1940_] = _e1907_.member_4_;
                                                                    let _e1944_ = (640u + _e1923_);
                                                                    if (_e1944_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e1944_] = _e1907_.member_5_;
                                                                }
                                                                workgroupBarrier();
                                                                if _e1240_ {
                                                                    let _e1947_ = (_e1238_ & 127u);
                                                                    if (_e1947_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1950_ = scan_scratch[_e1947_];
                                                                    let _e1951_ = (128u + _e1947_);
                                                                    if (_e1951_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1954_ = scan_scratch[_e1951_];
                                                                    let _e1955_ = (256u + _e1947_);
                                                                    if (_e1955_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1958_ = scan_scratch[_e1955_];
                                                                    let _e1959_ = (384u + _e1947_);
                                                                    if (_e1959_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1962_ = scan_scratch[_e1959_];
                                                                    let _e1963_ = (512u + _e1947_);
                                                                    if (_e1963_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1966_ = scan_scratch[_e1963_];
                                                                    let _e1967_ = (640u + _e1947_);
                                                                    if (_e1967_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    let _e1970_ = scan_scratch[_e1967_];
                                                                    phi_5782_ = type_16_(((_e1907_.member * _e1950_) + (_e1907_.member_1_ * _e1958_)), ((_e1907_.member * _e1954_) + (_e1907_.member_1_ * _e1962_)), ((_e1907_.member_2_ * _e1950_) + (_e1907_.member_3_ * _e1958_)), ((_e1907_.member_2_ * _e1954_) + (_e1907_.member_3_ * _e1962_)), (((_e1907_.member * _e1966_) + (_e1907_.member_1_ * _e1970_)) + _e1907_.member_4_), (((_e1907_.member_2_ * _e1966_) + (_e1907_.member_3_ * _e1970_)) + _e1907_.member_5_));
                                                                    phi_5783_ = type_16_(_e1950_, _e1954_, _e1958_, _e1962_, _e1966_, _e1970_);
                                                                } else {
                                                                    phi_5782_ = type_16_(1f, 0f, 0f, 1f, 0f, 0f);
                                                                    phi_5783_ = type_16_(1f, 0f, 0f, 1f, 0f, 0f);
                                                                }
                                                                let _e2000_ = phi_5782_;
                                                                let _e2002_ = phi_5783_;
                                                                workgroupBarrier();
                                                                if _e1240_ {
                                                                    let _e2003_ = (_e1238_ & 127u);
                                                                    if (_e2003_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2003_] = _e2000_.member;
                                                                    let _e2008_ = (128u + _e2003_);
                                                                    if (_e2008_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2008_] = _e2000_.member_1_;
                                                                    let _e2012_ = (256u + _e2003_);
                                                                    if (_e2012_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2012_] = _e2000_.member_2_;
                                                                    let _e2016_ = (384u + _e2003_);
                                                                    if (_e2016_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2016_] = _e2000_.member_3_;
                                                                    let _e2020_ = (512u + _e2003_);
                                                                    if (_e2020_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2020_] = _e2000_.member_4_;
                                                                    let _e2024_ = (640u + _e2003_);
                                                                    if (_e2024_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2024_] = _e2000_.member_5_;
                                                                }
                                                                workgroupBarrier();
                                                                if _e1345_ {
                                                                    let _e2027_ = (_e1236_ & 127u);
                                                                    if (_e2027_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2030_ = scan_scratch[_e2027_];
                                                                    let _e2031_ = (128u + _e2027_);
                                                                    if (_e2031_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2034_ = scan_scratch[_e2031_];
                                                                    let _e2035_ = (256u + _e2027_);
                                                                    if (_e2035_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2038_ = scan_scratch[_e2035_];
                                                                    let _e2039_ = (384u + _e2027_);
                                                                    if (_e2039_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2042_ = scan_scratch[_e2039_];
                                                                    let _e2043_ = (512u + _e2027_);
                                                                    if (_e2043_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2046_ = scan_scratch[_e2043_];
                                                                    let _e2047_ = (640u + _e2027_);
                                                                    if (_e2047_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2050_ = scan_scratch[_e2047_];
                                                                    phi_5889_ = type_16_(_e2030_, _e2034_, _e2038_, _e2042_, _e2046_, _e2050_);
                                                                } else {
                                                                    phi_5889_ = type_16_(1f, 0f, 0f, 1f, 0f, 0f);
                                                                }
                                                                let _e2053_ = phi_5889_;
                                                                phi_5891_ = 1u;
                                                                phi_5894_ = _e2053_;
                                                                loop {
                                                                    let _e2055_ = phi_5891_;
                                                                    let _e2057_ = phi_5894_;
                                                                    let _e2058_ = (_e2055_ < 128u);
                                                                    if _e2058_ {
                                                                        if _e1345_ {
                                                                            let _e2059_ = (_e1236_ >= _e2055_);
                                                                            if _e2059_ {
                                                                                let _e2061_ = ((_e1236_ - _e2055_) & 127u);
                                                                                if (_e2061_ < 1024u) {
                                                                                } else {
                                                                                    phi_9347_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2064_ = scan_scratch[_e2061_];
                                                                                let _e2065_ = (128u + _e2061_);
                                                                                if (_e2065_ < 1024u) {
                                                                                } else {
                                                                                    phi_9347_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2068_ = scan_scratch[_e2065_];
                                                                                let _e2069_ = (256u + _e2061_);
                                                                                if (_e2069_ < 1024u) {
                                                                                } else {
                                                                                    phi_9347_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2072_ = scan_scratch[_e2069_];
                                                                                let _e2073_ = (384u + _e2061_);
                                                                                if (_e2073_ < 1024u) {
                                                                                } else {
                                                                                    phi_9347_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2076_ = scan_scratch[_e2073_];
                                                                                let _e2077_ = (512u + _e2061_);
                                                                                if (_e2077_ < 1024u) {
                                                                                } else {
                                                                                    phi_9347_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2080_ = scan_scratch[_e2077_];
                                                                                let _e2081_ = (640u + _e2061_);
                                                                                if (_e2081_ < 1024u) {
                                                                                } else {
                                                                                    phi_9347_ = true;
                                                                                    break;
                                                                                }
                                                                                let _e2084_ = scan_scratch[_e2081_];
                                                                                phi_5994_ = type_16_(((_e2057_.member * _e2064_) + (_e2057_.member_1_ * _e2072_)), ((_e2057_.member * _e2068_) + (_e2057_.member_1_ * _e2076_)), ((_e2057_.member_2_ * _e2064_) + (_e2057_.member_3_ * _e2072_)), ((_e2057_.member_2_ * _e2068_) + (_e2057_.member_3_ * _e2076_)), (((_e2057_.member * _e2080_) + (_e2057_.member_1_ * _e2084_)) + _e2057_.member_4_), (((_e2057_.member_2_ * _e2080_) + (_e2057_.member_3_ * _e2084_)) + _e2057_.member_5_));
                                                                            } else {
                                                                                phi_5994_ = type_16_();
                                                                            }
                                                                            let _e2113_ = phi_5994_;
                                                                            phi_5996_ = _e2113_;
                                                                            phi_5997_ = select(true, false, _e2059_);
                                                                        } else {
                                                                            phi_5996_ = type_16_();
                                                                            phi_5997_ = true;
                                                                        }
                                                                        let _e2116_ = phi_5996_;
                                                                        let _e2118_ = phi_5997_;
                                                                        if _e2118_ {
                                                                            phi_6001_ = _e2057_;
                                                                        } else {
                                                                            phi_6001_ = _e2116_;
                                                                        }
                                                                        let _e2120_ = phi_6001_;
                                                                        workgroupBarrier();
                                                                        if _e1345_ {
                                                                            let _e2121_ = (_e1236_ & 127u);
                                                                            if (_e2121_ < 1024u) {
                                                                            } else {
                                                                                phi_9347_ = true;
                                                                                break;
                                                                            }
                                                                            scan_scratch[_e2121_] = _e2120_.member;
                                                                            let _e2126_ = (128u + _e2121_);
                                                                            if (_e2126_ < 1024u) {
                                                                            } else {
                                                                                phi_9347_ = true;
                                                                                break;
                                                                            }
                                                                            scan_scratch[_e2126_] = _e2120_.member_1_;
                                                                            let _e2130_ = (256u + _e2121_);
                                                                            if (_e2130_ < 1024u) {
                                                                            } else {
                                                                                phi_9347_ = true;
                                                                                break;
                                                                            }
                                                                            scan_scratch[_e2130_] = _e2120_.member_2_;
                                                                            let _e2134_ = (384u + _e2121_);
                                                                            if (_e2134_ < 1024u) {
                                                                            } else {
                                                                                phi_9347_ = true;
                                                                                break;
                                                                            }
                                                                            scan_scratch[_e2134_] = _e2120_.member_3_;
                                                                            let _e2138_ = (512u + _e2121_);
                                                                            if (_e2138_ < 1024u) {
                                                                            } else {
                                                                                phi_9347_ = true;
                                                                                break;
                                                                            }
                                                                            scan_scratch[_e2138_] = _e2120_.member_4_;
                                                                            let _e2142_ = (640u + _e2121_);
                                                                            if (_e2142_ < 1024u) {
                                                                            } else {
                                                                                phi_9347_ = true;
                                                                                break;
                                                                            }
                                                                            scan_scratch[_e2142_] = _e2120_.member_5_;
                                                                            phi_6054_ = _e2120_;
                                                                        } else {
                                                                            phi_6054_ = _e2057_;
                                                                        }
                                                                        let _e2146_ = phi_6054_;
                                                                        workgroupBarrier();
                                                                        phi_5892_ = (_e2055_ << bitcast<u32>(1i));
                                                                        phi_5895_ = _e2146_;
                                                                    } else {
                                                                        phi_5892_ = u32();
                                                                        phi_5895_ = type_16_();
                                                                    }
                                                                    let _e2150_ = phi_5892_;
                                                                    let _e2152_ = phi_5895_;
                                                                    phi_5891_ = _e2150_;
                                                                    phi_5894_ = _e2152_;
                                                                    phi_9347_ = _e1474_;
                                                                    if !(_e2058_) {
                                                                        break;
                                                                    }
                                                                }
                                                                let _e2155_ = phi_9347_;
                                                                phi_9507_ = _e2155_;
                                                                if _e2155_ {
                                                                    break;
                                                                }
                                                                if _e1475_ {
                                                                    phi_6118_ = array<f32, 2>(_e1914_, _e1921_);
                                                                } else {
                                                                    let _e2157_ = ((_e1238_ - 1u) & 127u);
                                                                    if (_e2157_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2160_ = scan_scratch[_e2157_];
                                                                    let _e2161_ = (128u + _e2157_);
                                                                    if (_e2161_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2164_ = scan_scratch[_e2161_];
                                                                    let _e2165_ = (256u + _e2157_);
                                                                    if (_e2165_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2168_ = scan_scratch[_e2165_];
                                                                    let _e2169_ = (384u + _e2157_);
                                                                    if (_e2169_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2172_ = scan_scratch[_e2169_];
                                                                    let _e2173_ = (512u + _e2157_);
                                                                    if (_e2173_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2176_ = scan_scratch[_e2173_];
                                                                    let _e2177_ = (640u + _e2157_);
                                                                    if (_e2177_ < 1024u) {
                                                                    } else {
                                                                        phi_9507_ = true;
                                                                        break;
                                                                    }
                                                                    let _e2180_ = scan_scratch[_e2177_];
                                                                    phi_6118_ = array<f32, 2>((((_e2160_ * _e1914_) + (_e2164_ * _e1921_)) + _e2176_), (((_e2168_ * _e1914_) + (_e2172_ * _e1921_)) + _e2180_));
                                                                }
                                                                let _e2191_ = phi_6118_;
                                                                if _e1240_ {
                                                                    phi_6141_ = array<f32, 2>((((_e2002_.member * _e2191_[0]) + (_e2002_.member_1_ * _e2191_[1])) + _e2002_.member_4_), (((_e2002_.member_2_ * _e2191_[0]) + (_e2002_.member_3_ * _e2191_[1])) + _e2002_.member_5_));
                                                                } else {
                                                                    phi_6141_ = _e2191_;
                                                                }
                                                                let _e2210_ = phi_6141_;
                                                                workgroupBarrier();
                                                                if _e1531_ {
                                                                    phi_6152_ = 0u;
                                                                } else {
                                                                    if (_e306_ <= 256u) {
                                                                        phi_6151_ = (_e306_ - 1u);
                                                                    } else {
                                                                        phi_6151_ = 255u;
                                                                    }
                                                                    let _e2214_ = phi_6151_;
                                                                    phi_6152_ = _e2214_;
                                                                }
                                                                let _e2216_ = phi_6152_;
                                                                if _e1531_ {
                                                                    if (_e1236_ == 0u) {
                                                                        scan_scratch[0] = _e1914_;
                                                                        scan_scratch[1] = _e1921_;
                                                                    }
                                                                } else {
                                                                    if (_e1236_ == _e2216_) {
                                                                        let _e2234_ = bitcast<u32>((((_e1907_.member * _e2210_[0]) + (_e1907_.member_1_ * _e2210_[1])) + _e1907_.member_4_));
                                                                        let _e2235_ = (_e2234_ & 2139095040u);
                                                                        if (_e2235_ == 2139095040u) {
                                                                            phi_6195_ = true;
                                                                        } else {
                                                                            phi_6195_ = (_e2235_ == 0u);
                                                                        }
                                                                        let _e2239_ = phi_6195_;
                                                                        scan_scratch[0] = bitcast<f32>(select(_e2234_, 0u, _e2239_));
                                                                        let _e2242_ = bitcast<u32>((((_e1907_.member_2_ * _e2210_[0]) + (_e1907_.member_3_ * _e2210_[1])) + _e1907_.member_5_));
                                                                        let _e2243_ = (_e2242_ & 2139095040u);
                                                                        if (_e2243_ == 2139095040u) {
                                                                            phi_6212_ = true;
                                                                        } else {
                                                                            phi_6212_ = (_e2243_ == 0u);
                                                                        }
                                                                        let _e2247_ = phi_6212_;
                                                                        scan_scratch[1] = bitcast<f32>(select(_e2242_, 0u, _e2247_));
                                                                    }
                                                                }
                                                                workgroupBarrier();
                                                                let _e2251_ = scan_scratch[0];
                                                                let _e2252_ = scan_scratch[1];
                                                                workgroupBarrier();
                                                                switch bitcast<i32>(_e846_) {
                                                                    case 0: {
                                                                        phi_6233_ = vec4<f32>(_e2251_, _e826_.y, _e826_.z, _e826_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_6233_ = vec4<f32>(_e826_.x, _e2251_, _e826_.z, _e826_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_6233_ = vec4<f32>(_e826_.x, _e826_.y, _e2251_, _e826_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_6233_ = vec4<f32>(_e826_.x, _e826_.y, _e826_.z, _e2251_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e2275_ = phi_6233_;
                                                                switch bitcast<i32>(_e846_) {
                                                                    case 0: {
                                                                        phi_6244_ = vec4<f32>(_e2252_, _e824_.y, _e824_.z, _e824_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_6244_ = vec4<f32>(_e824_.x, _e2252_, _e824_.z, _e824_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_6244_ = vec4<f32>(_e824_.x, _e824_.y, _e2252_, _e824_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_6244_ = vec4<f32>(_e824_.x, _e824_.y, _e824_.z, _e2252_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e2298_ = phi_6244_;
                                                                if _e300_ {
                                                                    let _e2300_ = (_e1039_ - _e2210_[1]);
                                                                    let _e2304_ = ((_e1894_ * _e2210_[0]) + (_e1895_ * _e2300_));
                                                                    let _e2308_ = ((_e2210_[1] + (_e1895_ * _e2210_[0])) + (_e1896_ * _e2300_));
                                                                    let _e2312_ = bitcast<u32>(_e2308_);
                                                                    let _e2313_ = (_e2312_ & 2139095040u);
                                                                    if (_e2313_ == 2139095040u) {
                                                                        phi_6273_ = true;
                                                                    } else {
                                                                        phi_6273_ = (_e2313_ == 0u);
                                                                    }
                                                                    let _e2317_ = phi_6273_;
                                                                    let _e2319_ = bitcast<f32>(select(_e2312_, 0u, _e2317_));
                                                                    switch bitcast<i32>(_e846_) {
                                                                        case 0: {
                                                                            phi_6289_ = vec4<f32>(_e2319_, _e836_.y, _e836_.z, _e836_.w);
                                                                            break;
                                                                        }
                                                                        case 1: {
                                                                            phi_6289_ = vec4<f32>(_e836_.x, _e2319_, _e836_.z, _e836_.w);
                                                                            break;
                                                                        }
                                                                        case 2: {
                                                                            phi_6289_ = vec4<f32>(_e836_.x, _e836_.y, _e2319_, _e836_.w);
                                                                            break;
                                                                        }
                                                                        default: {
                                                                            phi_6289_ = vec4<f32>(_e836_.x, _e836_.y, _e836_.z, _e2319_);
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e2342_ = phi_6289_;
                                                                    let _e2343_ = bitcast<u32>(_e2304_);
                                                                    let _e2344_ = (_e2343_ & 2139095040u);
                                                                    if (_e2344_ == 2139095040u) {
                                                                        phi_6300_ = true;
                                                                    } else {
                                                                        phi_6300_ = (_e2344_ == 0u);
                                                                    }
                                                                    let _e2348_ = phi_6300_;
                                                                    let _e2350_ = bitcast<f32>(select(_e2343_, 0u, _e2348_));
                                                                    switch bitcast<i32>(_e846_) {
                                                                        case 0: {
                                                                            phi_6316_ = vec4<f32>(_e2350_, _e834_.y, _e834_.z, _e834_.w);
                                                                            break;
                                                                        }
                                                                        case 1: {
                                                                            phi_6316_ = vec4<f32>(_e834_.x, _e2350_, _e834_.z, _e834_.w);
                                                                            break;
                                                                        }
                                                                        case 2: {
                                                                            phi_6316_ = vec4<f32>(_e834_.x, _e834_.y, _e2350_, _e834_.w);
                                                                            break;
                                                                        }
                                                                        default: {
                                                                            phi_6316_ = vec4<f32>(_e834_.x, _e834_.y, _e834_.z, _e2350_);
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e2373_ = phi_6316_;
                                                                    let _e2374_ = bitcast<u32>(((_e1039_ - (_e1880_ * _e2304_)) - _e2308_));
                                                                    let _e2375_ = (_e2374_ & 2139095040u);
                                                                    if (_e2375_ == 2139095040u) {
                                                                        phi_6327_ = true;
                                                                    } else {
                                                                        phi_6327_ = (_e2375_ == 0u);
                                                                    }
                                                                    let _e2379_ = phi_6327_;
                                                                    let _e2381_ = bitcast<f32>(select(_e2374_, 0u, _e2379_));
                                                                    switch bitcast<i32>(_e846_) {
                                                                        case 0: {
                                                                            phi_6343_ = vec4<f32>(_e2381_, _e832_.y, _e832_.z, _e832_.w);
                                                                            break;
                                                                        }
                                                                        case 1: {
                                                                            phi_6343_ = vec4<f32>(_e832_.x, _e2381_, _e832_.z, _e832_.w);
                                                                            break;
                                                                        }
                                                                        case 2: {
                                                                            phi_6343_ = vec4<f32>(_e832_.x, _e832_.y, _e2381_, _e832_.w);
                                                                            break;
                                                                        }
                                                                        default: {
                                                                            phi_6343_ = vec4<f32>(_e832_.x, _e832_.y, _e832_.z, _e2381_);
                                                                            break;
                                                                        }
                                                                    }
                                                                    let _e2404_ = phi_6343_;
                                                                    phi_6344_ = _e2404_;
                                                                    phi_6345_ = _e2373_;
                                                                    phi_6346_ = _e2342_;
                                                                } else {
                                                                    phi_6344_ = _e832_;
                                                                    phi_6345_ = _e834_;
                                                                    phi_6346_ = _e836_;
                                                                }
                                                                let _e2406_ = phi_6344_;
                                                                let _e2408_ = phi_6345_;
                                                                let _e2410_ = phi_6346_;
                                                                phi_9473_ = _e2155_;
                                                                phi_6347_ = _e2298_;
                                                                phi_6348_ = _e2275_;
                                                                phi_6349_ = _e2406_;
                                                                phi_6350_ = _e2408_;
                                                                phi_6351_ = _e2410_;
                                                            }
                                                            let _e2412_ = phi_9473_;
                                                            let _e2414_ = phi_6347_;
                                                            let _e2416_ = phi_6348_;
                                                            let _e2418_ = phi_6349_;
                                                            let _e2420_ = phi_6350_;
                                                            let _e2422_ = phi_6351_;
                                                            phi_9472_ = _e2412_;
                                                            phi_6352_ = _e2414_;
                                                            phi_6353_ = _e2416_;
                                                            phi_6354_ = _e1625_;
                                                            phi_6355_ = _e1602_;
                                                            phi_6356_ = _e2418_;
                                                            phi_6357_ = _e2420_;
                                                            phi_6358_ = _e2422_;
                                                            phi_6359_ = _e1733_;
                                                            phi_6360_ = _e1735_;
                                                            phi_6361_ = _e1737_;
                                                        }
                                                        let _e2424_ = phi_9472_;
                                                        let _e2426_ = phi_6352_;
                                                        let _e2428_ = phi_6353_;
                                                        let _e2430_ = phi_6354_;
                                                        let _e2432_ = phi_6355_;
                                                        let _e2434_ = phi_6356_;
                                                        let _e2436_ = phi_6357_;
                                                        let _e2438_ = phi_6358_;
                                                        let _e2440_ = phi_6359_;
                                                        let _e2442_ = phi_6360_;
                                                        let _e2444_ = phi_6361_;
                                                        phi_9471_ = _e2424_;
                                                        phi_6362_ = _e2426_;
                                                        phi_6363_ = _e2428_;
                                                        phi_6364_ = _e2430_;
                                                        phi_6365_ = _e2432_;
                                                        phi_6366_ = _e2434_;
                                                        phi_6367_ = _e2436_;
                                                        phi_6368_ = _e2438_;
                                                        phi_6369_ = _e2440_;
                                                        phi_6370_ = _e2442_;
                                                        phi_6371_ = _e2444_;
                                                        phi_6372_ = _e1050_;
                                                    } else {
                                                        phi_9471_ = _e822_;
                                                        phi_6362_ = vec4<f32>();
                                                        phi_6363_ = vec4<f32>();
                                                        phi_6364_ = vec4<f32>();
                                                        phi_6365_ = vec4<f32>();
                                                        phi_6366_ = vec4<f32>();
                                                        phi_6367_ = vec4<f32>();
                                                        phi_6368_ = vec4<f32>();
                                                        phi_6369_ = vec4<f32>();
                                                        phi_6370_ = vec4<f32>();
                                                        phi_6371_ = vec4<f32>();
                                                        phi_6372_ = true;
                                                    }
                                                    let _e2446_ = phi_9471_;
                                                    let _e2448_ = phi_6362_;
                                                    let _e2450_ = phi_6363_;
                                                    let _e2452_ = phi_6364_;
                                                    let _e2454_ = phi_6365_;
                                                    let _e2456_ = phi_6366_;
                                                    let _e2458_ = phi_6367_;
                                                    let _e2460_ = phi_6368_;
                                                    let _e2462_ = phi_6369_;
                                                    let _e2464_ = phi_6370_;
                                                    let _e2466_ = phi_6371_;
                                                    let _e2468_ = phi_6372_;
                                                    if _e2468_ {
                                                        let _e2471_ = (1f + (_e877_ * (_e877_ + _e908_)));
                                                        let _e2474_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2471_)));
                                                        let _e2478_ = (_e2474_ + (_e2474_ * (1f - (_e2471_ * _e2474_))));
                                                        let _e2482_ = (_e2478_ + (_e2478_ * (1f - (_e2471_ * _e2478_))));
                                                        let _e2483_ = (_e877_ * _e2482_);
                                                        let _e2484_ = (_e877_ * _e2483_);
                                                        if _e121_ {
                                                            switch bitcast<i32>(_e846_) {
                                                                case 0: {
                                                                    phi_6405_ = _e830_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6405_ = _e830_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6405_ = _e830_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6405_ = _e830_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e3079_ = phi_6405_;
                                                            switch bitcast<i32>(_e846_) {
                                                                case 0: {
                                                                    phi_6416_ = _e828_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6416_ = _e828_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6416_ = _e828_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6416_ = _e828_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e3086_ = phi_6416_;
                                                            let _e3087_ = array<f32, 2>(_e3079_, _e3086_);
                                                            let _e3088_ = (_e96_ & 255u);
                                                            let _e3089_ = (_e2483_ + _e2483_);
                                                            let _e3090_ = (_e2484_ + _e2484_);
                                                            let _e3092_ = ((_e2482_ + _e2482_) - 1f);
                                                            let _e3093_ = -(_e3089_);
                                                            let _e3094_ = (1f - _e3090_);
                                                            if _e300_ {
                                                                phi_6429_ = (_e3089_ * _e1018_);
                                                            } else {
                                                                phi_6429_ = 0f;
                                                            }
                                                            let _e3097_ = phi_6429_;
                                                            if _e300_ {
                                                                phi_6434_ = (_e3090_ * _e1018_);
                                                            } else {
                                                                phi_6434_ = 0f;
                                                            }
                                                            let _e3100_ = phi_6434_;
                                                            let _e3101_ = (_e3088_ == 0u);
                                                            if _e3101_ {
                                                                if (_e306_ > 0u) {
                                                                    phi_6451_ = (_e3100_ + ((_e3089_ * _e3079_) + (_e3094_ * _e3086_)));
                                                                    phi_6452_ = (_e3097_ + ((_e3092_ * _e3079_) + (_e3093_ * _e3086_)));
                                                                } else {
                                                                    phi_6451_ = _e3100_;
                                                                    phi_6452_ = _e3097_;
                                                                }
                                                                let _e3112_ = phi_6451_;
                                                                let _e3114_ = phi_6452_;
                                                                phi_6453_ = _e3112_;
                                                                phi_6454_ = _e3114_;
                                                            } else {
                                                                phi_6453_ = _e3100_;
                                                                phi_6454_ = _e3097_;
                                                            }
                                                            let _e3116_ = phi_6453_;
                                                            let _e3118_ = phi_6454_;
                                                            let _e3119_ = (_e3088_ < 1024u);
                                                            if _e3119_ {
                                                            } else {
                                                                phi_9507_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e3088_] = _e3118_;
                                                            let _e3121_ = (256u + _e3088_);
                                                            let _e3122_ = (_e3121_ < 1024u);
                                                            if _e3122_ {
                                                            } else {
                                                                phi_9507_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e3121_] = _e3116_;
                                                            workgroupBarrier();
                                                            phi_6469_ = _e3094_;
                                                            phi_6472_ = _e3089_;
                                                            phi_6474_ = _e3093_;
                                                            phi_6476_ = _e3092_;
                                                            phi_6478_ = 1u;
                                                            phi_6480_ = _e3116_;
                                                            phi_6482_ = _e3118_;
                                                            loop {
                                                                let _e3125_ = phi_6469_;
                                                                let _e3127_ = phi_6472_;
                                                                let _e3129_ = phi_6474_;
                                                                let _e3131_ = phi_6476_;
                                                                let _e3133_ = phi_6478_;
                                                                let _e3135_ = phi_6480_;
                                                                let _e3137_ = phi_6482_;
                                                                let _e3138_ = (_e3133_ < 256u);
                                                                if _e3138_ {
                                                                    if (_e3088_ >= _e3133_) {
                                                                        let _e3141_ = ((_e3088_ - _e3133_) & 255u);
                                                                        if (_e3141_ < 1024u) {
                                                                        } else {
                                                                            phi_9497_ = true;
                                                                            break;
                                                                        }
                                                                        let _e3144_ = scan_scratch[_e3141_];
                                                                        let _e3145_ = (256u + _e3141_);
                                                                        if (_e3145_ < 1024u) {
                                                                        } else {
                                                                            phi_9497_ = true;
                                                                            break;
                                                                        }
                                                                        let _e3148_ = scan_scratch[_e3145_];
                                                                        phi_6519_ = (((_e3127_ * _e3144_) + (_e3125_ * _e3148_)) + _e3135_);
                                                                        phi_6520_ = (((_e3131_ * _e3144_) + (_e3129_ * _e3148_)) + _e3137_);
                                                                    } else {
                                                                        phi_6519_ = _e3135_;
                                                                        phi_6520_ = _e3137_;
                                                                    }
                                                                    let _e3158_ = phi_6519_;
                                                                    let _e3160_ = phi_6520_;
                                                                    workgroupBarrier();
                                                                    if _e3119_ {
                                                                    } else {
                                                                        phi_9497_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e3088_] = _e3160_;
                                                                    if _e3122_ {
                                                                    } else {
                                                                        phi_9497_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e3121_] = _e3158_;
                                                                    let _e3164_ = (_e3131_ + _e3125_);
                                                                    workgroupBarrier();
                                                                    phi_6470_ = ((_e3127_ * _e3129_) + (_e3125_ * _e3125_));
                                                                    phi_6473_ = (_e3127_ * _e3164_);
                                                                    phi_6475_ = (_e3129_ * _e3164_);
                                                                    phi_6477_ = ((_e3131_ * _e3131_) + (_e3129_ * _e3127_));
                                                                    phi_6479_ = (_e3133_ << bitcast<u32>(1i));
                                                                    phi_6481_ = _e3158_;
                                                                    phi_6483_ = _e3160_;
                                                                } else {
                                                                    phi_6470_ = f32();
                                                                    phi_6473_ = f32();
                                                                    phi_6475_ = f32();
                                                                    phi_6477_ = f32();
                                                                    phi_6479_ = u32();
                                                                    phi_6481_ = f32();
                                                                    phi_6483_ = f32();
                                                                }
                                                                let _e3173_ = phi_6470_;
                                                                let _e3175_ = phi_6473_;
                                                                let _e3177_ = phi_6475_;
                                                                let _e3179_ = phi_6477_;
                                                                let _e3181_ = phi_6479_;
                                                                let _e3183_ = phi_6481_;
                                                                let _e3185_ = phi_6483_;
                                                                phi_6469_ = _e3173_;
                                                                phi_6472_ = _e3175_;
                                                                phi_6474_ = _e3177_;
                                                                phi_6476_ = _e3179_;
                                                                phi_6478_ = _e3181_;
                                                                phi_6480_ = _e3183_;
                                                                phi_6482_ = _e3185_;
                                                                phi_9497_ = _e2446_;
                                                                if !(_e3138_) {
                                                                    break;
                                                                }
                                                            }
                                                            let _e3188_ = phi_9497_;
                                                            phi_9507_ = _e3188_;
                                                            if _e3188_ {
                                                                break;
                                                            }
                                                            if _e3101_ {
                                                                phi_6569_ = _e3087_;
                                                            } else {
                                                                let _e3190_ = ((_e3088_ - 1u) & 255u);
                                                                if (_e3190_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e3193_ = scan_scratch[_e3190_];
                                                                let _e3194_ = (256u + _e3190_);
                                                                if (_e3194_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e3197_ = scan_scratch[_e3194_];
                                                                phi_6569_ = array<f32, 2>(_e3193_, _e3197_);
                                                            }
                                                            let _e3200_ = phi_6569_;
                                                            if (_e306_ > 0u) {
                                                                if (_e306_ <= 256u) {
                                                                    phi_6579_ = (_e306_ - 1u);
                                                                } else {
                                                                    phi_6579_ = 255u;
                                                                }
                                                                let _e3205_ = phi_6579_;
                                                                if (_e3205_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e3208_ = scan_scratch[_e3205_];
                                                                let _e3209_ = bitcast<u32>(_e3208_);
                                                                let _e3210_ = (_e3209_ & 2139095040u);
                                                                if (_e3210_ == 2139095040u) {
                                                                    phi_6597_ = true;
                                                                } else {
                                                                    phi_6597_ = (_e3210_ == 0u);
                                                                }
                                                                let _e3214_ = phi_6597_;
                                                                let _e3217_ = (256u + _e3205_);
                                                                if (_e3217_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e3220_ = scan_scratch[_e3217_];
                                                                let _e3221_ = bitcast<u32>(_e3220_);
                                                                let _e3222_ = (_e3221_ & 2139095040u);
                                                                if (_e3222_ == 2139095040u) {
                                                                    phi_6621_ = true;
                                                                } else {
                                                                    phi_6621_ = (_e3222_ == 0u);
                                                                }
                                                                let _e3226_ = phi_6621_;
                                                                phi_6628_ = array<f32, 2>(bitcast<f32>(select(_e3209_, 0u, _e3214_)), bitcast<f32>(select(_e3221_, 0u, _e3226_)));
                                                            } else {
                                                                phi_6628_ = _e3087_;
                                                            }
                                                            let _e3231_ = phi_6628_;
                                                            workgroupBarrier();
                                                            switch bitcast<i32>(_e846_) {
                                                                case 0: {
                                                                    phi_6640_ = vec4<f32>(_e3231_[0], _e830_.y, _e830_.z, _e830_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6640_ = vec4<f32>(_e830_.x, _e3231_[0], _e830_.z, _e830_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6640_ = vec4<f32>(_e830_.x, _e830_.y, _e3231_[0], _e830_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6640_ = vec4<f32>(_e830_.x, _e830_.y, _e830_.z, _e3231_[0]);
                                                                    break;
                                                                }
                                                            }
                                                            let _e3255_ = phi_6640_;
                                                            switch bitcast<i32>(_e846_) {
                                                                case 0: {
                                                                    phi_6652_ = vec4<f32>(_e3231_[1], _e828_.y, _e828_.z, _e828_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6652_ = vec4<f32>(_e828_.x, _e3231_[1], _e828_.z, _e828_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6652_ = vec4<f32>(_e828_.x, _e828_.y, _e3231_[1], _e828_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6652_ = vec4<f32>(_e828_.x, _e828_.y, _e828_.z, _e3231_[1]);
                                                                    break;
                                                                }
                                                            }
                                                            let _e3279_ = phi_6652_;
                                                            if _e300_ {
                                                                let _e3281_ = (_e1018_ - _e3200_[1]);
                                                                let _e3285_ = ((_e2482_ * _e3200_[0]) + (_e2483_ * _e3281_));
                                                                let _e3289_ = ((_e3200_[1] + (_e2483_ * _e3200_[0])) + (_e2484_ * _e3281_));
                                                                let _e3293_ = bitcast<u32>(_e3289_);
                                                                let _e3294_ = (_e3293_ & 2139095040u);
                                                                if (_e3294_ == 2139095040u) {
                                                                    phi_6681_ = true;
                                                                } else {
                                                                    phi_6681_ = (_e3294_ == 0u);
                                                                }
                                                                let _e3298_ = phi_6681_;
                                                                let _e3300_ = bitcast<f32>(select(_e3293_, 0u, _e3298_));
                                                                switch bitcast<i32>(_e846_) {
                                                                    case 0: {
                                                                        phi_6697_ = vec4<f32>(_e3300_, _e842_.y, _e842_.z, _e842_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_6697_ = vec4<f32>(_e842_.x, _e3300_, _e842_.z, _e842_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_6697_ = vec4<f32>(_e842_.x, _e842_.y, _e3300_, _e842_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_6697_ = vec4<f32>(_e842_.x, _e842_.y, _e842_.z, _e3300_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e3323_ = phi_6697_;
                                                                let _e3324_ = bitcast<u32>(_e3285_);
                                                                let _e3325_ = (_e3324_ & 2139095040u);
                                                                if (_e3325_ == 2139095040u) {
                                                                    phi_6708_ = true;
                                                                } else {
                                                                    phi_6708_ = (_e3325_ == 0u);
                                                                }
                                                                let _e3329_ = phi_6708_;
                                                                let _e3331_ = bitcast<f32>(select(_e3324_, 0u, _e3329_));
                                                                switch bitcast<i32>(_e846_) {
                                                                    case 0: {
                                                                        phi_6724_ = vec4<f32>(_e3331_, _e840_.y, _e840_.z, _e840_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_6724_ = vec4<f32>(_e840_.x, _e3331_, _e840_.z, _e840_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_6724_ = vec4<f32>(_e840_.x, _e840_.y, _e3331_, _e840_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_6724_ = vec4<f32>(_e840_.x, _e840_.y, _e840_.z, _e3331_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e3354_ = phi_6724_;
                                                                let _e3355_ = bitcast<u32>(((_e1018_ - (_e908_ * _e3285_)) - _e3289_));
                                                                let _e3356_ = (_e3355_ & 2139095040u);
                                                                if (_e3356_ == 2139095040u) {
                                                                    phi_6735_ = true;
                                                                } else {
                                                                    phi_6735_ = (_e3356_ == 0u);
                                                                }
                                                                let _e3360_ = phi_6735_;
                                                                let _e3362_ = bitcast<f32>(select(_e3355_, 0u, _e3360_));
                                                                switch bitcast<i32>(_e846_) {
                                                                    case 0: {
                                                                        phi_6751_ = vec4<f32>(_e3362_, _e838_.y, _e838_.z, _e838_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_6751_ = vec4<f32>(_e838_.x, _e3362_, _e838_.z, _e838_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_6751_ = vec4<f32>(_e838_.x, _e838_.y, _e3362_, _e838_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_6751_ = vec4<f32>(_e838_.x, _e838_.y, _e838_.z, _e3362_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e3385_ = phi_6751_;
                                                                phi_6752_ = _e3385_;
                                                                phi_6753_ = _e3354_;
                                                                phi_6754_ = _e3323_;
                                                            } else {
                                                                phi_6752_ = _e838_;
                                                                phi_6753_ = _e840_;
                                                                phi_6754_ = _e842_;
                                                            }
                                                            let _e3387_ = phi_6752_;
                                                            let _e3389_ = phi_6753_;
                                                            let _e3391_ = phi_6754_;
                                                            phi_9510_ = _e3188_;
                                                            phi_7409_ = _e824_;
                                                            phi_7410_ = _e826_;
                                                            phi_7411_ = _e3279_;
                                                            phi_7412_ = _e3255_;
                                                            phi_7413_ = _e832_;
                                                            phi_7414_ = _e834_;
                                                            phi_7415_ = _e836_;
                                                            phi_7416_ = _e3387_;
                                                            phi_7417_ = _e3389_;
                                                            phi_7418_ = _e3391_;
                                                        } else {
                                                            switch bitcast<i32>(_e846_) {
                                                                case 0: {
                                                                    phi_6765_ = _e830_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6765_ = _e830_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6765_ = _e830_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6765_ = _e830_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e2491_ = phi_6765_;
                                                            switch bitcast<i32>(_e846_) {
                                                                case 0: {
                                                                    phi_6776_ = _e828_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6776_ = _e828_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6776_ = _e828_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6776_ = _e828_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e2498_ = phi_6776_;
                                                            let _e2499_ = array<f32, 2>(_e2491_, _e2498_);
                                                            switch bitcast<i32>(_e846_) {
                                                                case 0: {
                                                                    phi_6788_ = _e826_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6788_ = _e826_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6788_ = _e826_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6788_ = _e826_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e2506_ = phi_6788_;
                                                            switch bitcast<i32>(_e846_) {
                                                                case 0: {
                                                                    phi_6799_ = _e824_.x;
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_6799_ = _e824_.y;
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_6799_ = _e824_.z;
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_6799_ = _e824_.w;
                                                                    break;
                                                                }
                                                            }
                                                            let _e2513_ = phi_6799_;
                                                            let _e2514_ = array<f32, 2>(_e2506_, _e2513_);
                                                            let _e2515_ = (_e96_ & 255u);
                                                            let _e2516_ = (_e2483_ + _e2483_);
                                                            let _e2517_ = (_e2484_ + _e2484_);
                                                            let _e2519_ = ((_e2482_ + _e2482_) - 1f);
                                                            let _e2520_ = -(_e2516_);
                                                            let _e2521_ = (1f - _e2517_);
                                                            if _e300_ {
                                                                phi_6812_ = (_e2516_ * _e1018_);
                                                            } else {
                                                                phi_6812_ = 0f;
                                                            }
                                                            let _e2524_ = phi_6812_;
                                                            if _e300_ {
                                                                phi_6817_ = (_e2517_ * _e1018_);
                                                            } else {
                                                                phi_6817_ = 0f;
                                                            }
                                                            let _e2527_ = phi_6817_;
                                                            if _e300_ {
                                                                phi_6822_ = (_e2516_ * _e1039_);
                                                            } else {
                                                                phi_6822_ = 0f;
                                                            }
                                                            let _e2530_ = phi_6822_;
                                                            if _e300_ {
                                                                phi_6827_ = (_e2517_ * _e1039_);
                                                            } else {
                                                                phi_6827_ = 0f;
                                                            }
                                                            let _e2533_ = phi_6827_;
                                                            let _e2534_ = (_e2515_ == 0u);
                                                            if _e2534_ {
                                                                if (_e306_ > 0u) {
                                                                    phi_6852_ = (_e2533_ + ((_e2516_ * _e2506_) + (_e2521_ * _e2513_)));
                                                                    phi_6853_ = (_e2530_ + ((_e2519_ * _e2506_) + (_e2520_ * _e2513_)));
                                                                    phi_6854_ = (_e2527_ + ((_e2516_ * _e2491_) + (_e2521_ * _e2498_)));
                                                                    phi_6855_ = (_e2524_ + ((_e2519_ * _e2491_) + (_e2520_ * _e2498_)));
                                                                } else {
                                                                    phi_6852_ = _e2533_;
                                                                    phi_6853_ = _e2530_;
                                                                    phi_6854_ = _e2527_;
                                                                    phi_6855_ = _e2524_;
                                                                }
                                                                let _e2553_ = phi_6852_;
                                                                let _e2555_ = phi_6853_;
                                                                let _e2557_ = phi_6854_;
                                                                let _e2559_ = phi_6855_;
                                                                phi_6856_ = _e2553_;
                                                                phi_6857_ = _e2555_;
                                                                phi_6858_ = _e2557_;
                                                                phi_6859_ = _e2559_;
                                                            } else {
                                                                phi_6856_ = _e2533_;
                                                                phi_6857_ = _e2530_;
                                                                phi_6858_ = _e2527_;
                                                                phi_6859_ = _e2524_;
                                                            }
                                                            let _e2561_ = phi_6856_;
                                                            let _e2563_ = phi_6857_;
                                                            let _e2565_ = phi_6858_;
                                                            let _e2567_ = phi_6859_;
                                                            let _e2568_ = (_e2515_ < 1024u);
                                                            if _e2568_ {
                                                            } else {
                                                                phi_9507_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2515_] = _e2567_;
                                                            let _e2570_ = (256u + _e2515_);
                                                            let _e2571_ = (_e2570_ < 1024u);
                                                            if _e2571_ {
                                                            } else {
                                                                phi_9507_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2570_] = _e2565_;
                                                            let _e2573_ = (512u + _e2515_);
                                                            let _e2574_ = (_e2573_ < 1024u);
                                                            if _e2574_ {
                                                            } else {
                                                                phi_9507_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2573_] = _e2563_;
                                                            let _e2576_ = (768u + _e2515_);
                                                            let _e2577_ = (_e2576_ < 1024u);
                                                            if _e2577_ {
                                                            } else {
                                                                phi_9507_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e2576_] = _e2561_;
                                                            workgroupBarrier();
                                                            phi_6888_ = _e2521_;
                                                            phi_6891_ = _e2516_;
                                                            phi_6893_ = _e2520_;
                                                            phi_6895_ = _e2519_;
                                                            phi_6897_ = 1u;
                                                            phi_6899_ = _e2561_;
                                                            phi_6901_ = _e2563_;
                                                            phi_6903_ = _e2565_;
                                                            phi_6905_ = _e2567_;
                                                            loop {
                                                                let _e2580_ = phi_6888_;
                                                                let _e2582_ = phi_6891_;
                                                                let _e2584_ = phi_6893_;
                                                                let _e2586_ = phi_6895_;
                                                                let _e2588_ = phi_6897_;
                                                                let _e2590_ = phi_6899_;
                                                                let _e2592_ = phi_6901_;
                                                                let _e2594_ = phi_6903_;
                                                                let _e2596_ = phi_6905_;
                                                                let _e2597_ = (_e2588_ < 256u);
                                                                if _e2597_ {
                                                                    if (_e2515_ >= _e2588_) {
                                                                        let _e2600_ = ((_e2515_ - _e2588_) & 255u);
                                                                        if (_e2600_ < 1024u) {
                                                                        } else {
                                                                            phi_9457_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2603_ = scan_scratch[_e2600_];
                                                                        let _e2604_ = (256u + _e2600_);
                                                                        if (_e2604_ < 1024u) {
                                                                        } else {
                                                                            phi_9457_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2607_ = scan_scratch[_e2604_];
                                                                        let _e2608_ = (512u + _e2600_);
                                                                        if (_e2608_ < 1024u) {
                                                                        } else {
                                                                            phi_9457_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2611_ = scan_scratch[_e2608_];
                                                                        let _e2612_ = (768u + _e2600_);
                                                                        if (_e2612_ < 1024u) {
                                                                        } else {
                                                                            phi_9457_ = true;
                                                                            break;
                                                                        }
                                                                        let _e2615_ = scan_scratch[_e2612_];
                                                                        phi_6966_ = (((_e2582_ * _e2611_) + (_e2580_ * _e2615_)) + _e2590_);
                                                                        phi_6967_ = (((_e2586_ * _e2611_) + (_e2584_ * _e2615_)) + _e2592_);
                                                                        phi_6968_ = (((_e2582_ * _e2603_) + (_e2580_ * _e2607_)) + _e2594_);
                                                                        phi_6969_ = (((_e2586_ * _e2603_) + (_e2584_ * _e2607_)) + _e2596_);
                                                                    } else {
                                                                        phi_6966_ = _e2590_;
                                                                        phi_6967_ = _e2592_;
                                                                        phi_6968_ = _e2594_;
                                                                        phi_6969_ = _e2596_;
                                                                    }
                                                                    let _e2633_ = phi_6966_;
                                                                    let _e2635_ = phi_6967_;
                                                                    let _e2637_ = phi_6968_;
                                                                    let _e2639_ = phi_6969_;
                                                                    workgroupBarrier();
                                                                    if _e2568_ {
                                                                    } else {
                                                                        phi_9457_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2515_] = _e2639_;
                                                                    if _e2571_ {
                                                                    } else {
                                                                        phi_9457_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2570_] = _e2637_;
                                                                    if _e2574_ {
                                                                    } else {
                                                                        phi_9457_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2573_] = _e2635_;
                                                                    if _e2577_ {
                                                                    } else {
                                                                        phi_9457_ = true;
                                                                        break;
                                                                    }
                                                                    scan_scratch[_e2576_] = _e2633_;
                                                                    let _e2643_ = (_e2586_ + _e2580_);
                                                                    workgroupBarrier();
                                                                    phi_6889_ = ((_e2582_ * _e2584_) + (_e2580_ * _e2580_));
                                                                    phi_6892_ = (_e2582_ * _e2643_);
                                                                    phi_6894_ = (_e2584_ * _e2643_);
                                                                    phi_6896_ = ((_e2586_ * _e2586_) + (_e2584_ * _e2582_));
                                                                    phi_6898_ = (_e2588_ << bitcast<u32>(1i));
                                                                    phi_6900_ = _e2633_;
                                                                    phi_6902_ = _e2635_;
                                                                    phi_6904_ = _e2637_;
                                                                    phi_6906_ = _e2639_;
                                                                } else {
                                                                    phi_6889_ = f32();
                                                                    phi_6892_ = f32();
                                                                    phi_6894_ = f32();
                                                                    phi_6896_ = f32();
                                                                    phi_6898_ = u32();
                                                                    phi_6900_ = f32();
                                                                    phi_6902_ = f32();
                                                                    phi_6904_ = f32();
                                                                    phi_6906_ = f32();
                                                                }
                                                                let _e2652_ = phi_6889_;
                                                                let _e2654_ = phi_6892_;
                                                                let _e2656_ = phi_6894_;
                                                                let _e2658_ = phi_6896_;
                                                                let _e2660_ = phi_6898_;
                                                                let _e2662_ = phi_6900_;
                                                                let _e2664_ = phi_6902_;
                                                                let _e2666_ = phi_6904_;
                                                                let _e2668_ = phi_6906_;
                                                                phi_6888_ = _e2652_;
                                                                phi_6891_ = _e2654_;
                                                                phi_6893_ = _e2656_;
                                                                phi_6895_ = _e2658_;
                                                                phi_6897_ = _e2660_;
                                                                phi_6899_ = _e2662_;
                                                                phi_6901_ = _e2664_;
                                                                phi_6903_ = _e2666_;
                                                                phi_6905_ = _e2668_;
                                                                phi_9457_ = _e2446_;
                                                                if !(_e2597_) {
                                                                    break;
                                                                }
                                                            }
                                                            let _e2671_ = phi_9457_;
                                                            phi_9507_ = _e2671_;
                                                            if _e2671_ {
                                                                break;
                                                            }
                                                            if _e2534_ {
                                                                phi_7049_ = _e2514_;
                                                                phi_7050_ = _e2499_;
                                                            } else {
                                                                let _e2673_ = ((_e2515_ - 1u) & 255u);
                                                                if (_e2673_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e2676_ = scan_scratch[_e2673_];
                                                                let _e2677_ = (256u + _e2673_);
                                                                if (_e2677_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e2680_ = scan_scratch[_e2677_];
                                                                let _e2682_ = (512u + _e2673_);
                                                                if (_e2682_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e2685_ = scan_scratch[_e2682_];
                                                                let _e2686_ = (768u + _e2673_);
                                                                if (_e2686_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e2689_ = scan_scratch[_e2686_];
                                                                phi_7049_ = array<f32, 2>(_e2685_, _e2689_);
                                                                phi_7050_ = array<f32, 2>(_e2676_, _e2680_);
                                                            }
                                                            let _e2692_ = phi_7049_;
                                                            let _e2694_ = phi_7050_;
                                                            if (_e306_ > 0u) {
                                                                if (_e306_ <= 256u) {
                                                                    phi_7060_ = (_e306_ - 1u);
                                                                } else {
                                                                    phi_7060_ = 255u;
                                                                }
                                                                let _e2699_ = phi_7060_;
                                                                if (_e2699_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e2702_ = scan_scratch[_e2699_];
                                                                let _e2703_ = bitcast<u32>(_e2702_);
                                                                let _e2704_ = (_e2703_ & 2139095040u);
                                                                if (_e2704_ == 2139095040u) {
                                                                    phi_7078_ = true;
                                                                } else {
                                                                    phi_7078_ = (_e2704_ == 0u);
                                                                }
                                                                let _e2708_ = phi_7078_;
                                                                let _e2711_ = (256u + _e2699_);
                                                                if (_e2711_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e2714_ = scan_scratch[_e2711_];
                                                                let _e2715_ = bitcast<u32>(_e2714_);
                                                                let _e2716_ = (_e2715_ & 2139095040u);
                                                                if (_e2716_ == 2139095040u) {
                                                                    phi_7102_ = true;
                                                                } else {
                                                                    phi_7102_ = (_e2716_ == 0u);
                                                                }
                                                                let _e2720_ = phi_7102_;
                                                                let _e2724_ = (512u + _e2699_);
                                                                if (_e2724_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e2727_ = scan_scratch[_e2724_];
                                                                let _e2728_ = bitcast<u32>(_e2727_);
                                                                let _e2729_ = (_e2728_ & 2139095040u);
                                                                if (_e2729_ == 2139095040u) {
                                                                    phi_7127_ = true;
                                                                } else {
                                                                    phi_7127_ = (_e2729_ == 0u);
                                                                }
                                                                let _e2733_ = phi_7127_;
                                                                let _e2736_ = (768u + _e2699_);
                                                                if (_e2736_ < 1024u) {
                                                                } else {
                                                                    phi_9507_ = true;
                                                                    break;
                                                                }
                                                                let _e2739_ = scan_scratch[_e2736_];
                                                                let _e2740_ = bitcast<u32>(_e2739_);
                                                                let _e2741_ = (_e2740_ & 2139095040u);
                                                                if (_e2741_ == 2139095040u) {
                                                                    phi_7151_ = true;
                                                                } else {
                                                                    phi_7151_ = (_e2741_ == 0u);
                                                                }
                                                                let _e2745_ = phi_7151_;
                                                                phi_7158_ = array<f32, 2>(bitcast<f32>(select(_e2728_, 0u, _e2733_)), bitcast<f32>(select(_e2740_, 0u, _e2745_)));
                                                                phi_7159_ = array<f32, 2>(bitcast<f32>(select(_e2703_, 0u, _e2708_)), bitcast<f32>(select(_e2715_, 0u, _e2720_)));
                                                            } else {
                                                                phi_7158_ = _e2514_;
                                                                phi_7159_ = _e2499_;
                                                            }
                                                            let _e2750_ = phi_7158_;
                                                            let _e2752_ = phi_7159_;
                                                            workgroupBarrier();
                                                            switch bitcast<i32>(_e846_) {
                                                                case 0: {
                                                                    phi_7171_ = vec4<f32>(_e2752_[0], _e830_.y, _e830_.z, _e830_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_7171_ = vec4<f32>(_e830_.x, _e2752_[0], _e830_.z, _e830_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_7171_ = vec4<f32>(_e830_.x, _e830_.y, _e2752_[0], _e830_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_7171_ = vec4<f32>(_e830_.x, _e830_.y, _e830_.z, _e2752_[0]);
                                                                    break;
                                                                }
                                                            }
                                                            let _e2776_ = phi_7171_;
                                                            switch bitcast<i32>(_e846_) {
                                                                case 0: {
                                                                    phi_7183_ = vec4<f32>(_e2752_[1], _e828_.y, _e828_.z, _e828_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_7183_ = vec4<f32>(_e828_.x, _e2752_[1], _e828_.z, _e828_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_7183_ = vec4<f32>(_e828_.x, _e828_.y, _e2752_[1], _e828_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_7183_ = vec4<f32>(_e828_.x, _e828_.y, _e828_.z, _e2752_[1]);
                                                                    break;
                                                                }
                                                            }
                                                            let _e2800_ = phi_7183_;
                                                            switch bitcast<i32>(_e846_) {
                                                                case 0: {
                                                                    phi_7195_ = vec4<f32>(_e2750_[0], _e826_.y, _e826_.z, _e826_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_7195_ = vec4<f32>(_e826_.x, _e2750_[0], _e826_.z, _e826_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_7195_ = vec4<f32>(_e826_.x, _e826_.y, _e2750_[0], _e826_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_7195_ = vec4<f32>(_e826_.x, _e826_.y, _e826_.z, _e2750_[0]);
                                                                    break;
                                                                }
                                                            }
                                                            let _e2824_ = phi_7195_;
                                                            switch bitcast<i32>(_e846_) {
                                                                case 0: {
                                                                    phi_7207_ = vec4<f32>(_e2750_[1], _e824_.y, _e824_.z, _e824_.w);
                                                                    break;
                                                                }
                                                                case 1: {
                                                                    phi_7207_ = vec4<f32>(_e824_.x, _e2750_[1], _e824_.z, _e824_.w);
                                                                    break;
                                                                }
                                                                case 2: {
                                                                    phi_7207_ = vec4<f32>(_e824_.x, _e824_.y, _e2750_[1], _e824_.w);
                                                                    break;
                                                                }
                                                                default: {
                                                                    phi_7207_ = vec4<f32>(_e824_.x, _e824_.y, _e824_.z, _e2750_[1]);
                                                                    break;
                                                                }
                                                            }
                                                            let _e2848_ = phi_7207_;
                                                            if _e300_ {
                                                                let _e2850_ = (_e1018_ - _e2694_[1]);
                                                                let _e2854_ = ((_e2482_ * _e2694_[0]) + (_e2483_ * _e2850_));
                                                                let _e2858_ = ((_e2694_[1] + (_e2483_ * _e2694_[0])) + (_e2484_ * _e2850_));
                                                                let _e2862_ = bitcast<u32>(_e2858_);
                                                                let _e2863_ = (_e2862_ & 2139095040u);
                                                                if (_e2863_ == 2139095040u) {
                                                                    phi_7236_ = true;
                                                                } else {
                                                                    phi_7236_ = (_e2863_ == 0u);
                                                                }
                                                                let _e2867_ = phi_7236_;
                                                                let _e2869_ = bitcast<f32>(select(_e2862_, 0u, _e2867_));
                                                                switch bitcast<i32>(_e846_) {
                                                                    case 0: {
                                                                        phi_7252_ = vec4<f32>(_e2869_, _e842_.y, _e842_.z, _e842_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_7252_ = vec4<f32>(_e842_.x, _e2869_, _e842_.z, _e842_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_7252_ = vec4<f32>(_e842_.x, _e842_.y, _e2869_, _e842_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_7252_ = vec4<f32>(_e842_.x, _e842_.y, _e842_.z, _e2869_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e2892_ = phi_7252_;
                                                                let _e2893_ = bitcast<u32>(_e2854_);
                                                                let _e2894_ = (_e2893_ & 2139095040u);
                                                                if (_e2894_ == 2139095040u) {
                                                                    phi_7263_ = true;
                                                                } else {
                                                                    phi_7263_ = (_e2894_ == 0u);
                                                                }
                                                                let _e2898_ = phi_7263_;
                                                                let _e2900_ = bitcast<f32>(select(_e2893_, 0u, _e2898_));
                                                                switch bitcast<i32>(_e846_) {
                                                                    case 0: {
                                                                        phi_7279_ = vec4<f32>(_e2900_, _e840_.y, _e840_.z, _e840_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_7279_ = vec4<f32>(_e840_.x, _e2900_, _e840_.z, _e840_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_7279_ = vec4<f32>(_e840_.x, _e840_.y, _e2900_, _e840_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_7279_ = vec4<f32>(_e840_.x, _e840_.y, _e840_.z, _e2900_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e2923_ = phi_7279_;
                                                                let _e2924_ = bitcast<u32>(((_e1018_ - (_e908_ * _e2854_)) - _e2858_));
                                                                let _e2925_ = (_e2924_ & 2139095040u);
                                                                if (_e2925_ == 2139095040u) {
                                                                    phi_7290_ = true;
                                                                } else {
                                                                    phi_7290_ = (_e2925_ == 0u);
                                                                }
                                                                let _e2929_ = phi_7290_;
                                                                let _e2931_ = bitcast<f32>(select(_e2924_, 0u, _e2929_));
                                                                switch bitcast<i32>(_e846_) {
                                                                    case 0: {
                                                                        phi_7306_ = vec4<f32>(_e2931_, _e838_.y, _e838_.z, _e838_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_7306_ = vec4<f32>(_e838_.x, _e2931_, _e838_.z, _e838_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_7306_ = vec4<f32>(_e838_.x, _e838_.y, _e2931_, _e838_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_7306_ = vec4<f32>(_e838_.x, _e838_.y, _e838_.z, _e2931_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e2954_ = phi_7306_;
                                                                let _e2956_ = (_e1039_ - _e2692_[1]);
                                                                let _e2960_ = ((_e2482_ * _e2692_[0]) + (_e2483_ * _e2956_));
                                                                let _e2964_ = ((_e2692_[1] + (_e2483_ * _e2692_[0])) + (_e2484_ * _e2956_));
                                                                let _e2968_ = bitcast<u32>(_e2964_);
                                                                let _e2969_ = (_e2968_ & 2139095040u);
                                                                if (_e2969_ == 2139095040u) {
                                                                    phi_7332_ = true;
                                                                } else {
                                                                    phi_7332_ = (_e2969_ == 0u);
                                                                }
                                                                let _e2973_ = phi_7332_;
                                                                let _e2975_ = bitcast<f32>(select(_e2968_, 0u, _e2973_));
                                                                switch bitcast<i32>(_e846_) {
                                                                    case 0: {
                                                                        phi_7348_ = vec4<f32>(_e2975_, _e836_.y, _e836_.z, _e836_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_7348_ = vec4<f32>(_e836_.x, _e2975_, _e836_.z, _e836_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_7348_ = vec4<f32>(_e836_.x, _e836_.y, _e2975_, _e836_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_7348_ = vec4<f32>(_e836_.x, _e836_.y, _e836_.z, _e2975_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e2998_ = phi_7348_;
                                                                let _e2999_ = bitcast<u32>(_e2960_);
                                                                let _e3000_ = (_e2999_ & 2139095040u);
                                                                if (_e3000_ == 2139095040u) {
                                                                    phi_7359_ = true;
                                                                } else {
                                                                    phi_7359_ = (_e3000_ == 0u);
                                                                }
                                                                let _e3004_ = phi_7359_;
                                                                let _e3006_ = bitcast<f32>(select(_e2999_, 0u, _e3004_));
                                                                switch bitcast<i32>(_e846_) {
                                                                    case 0: {
                                                                        phi_7375_ = vec4<f32>(_e3006_, _e834_.y, _e834_.z, _e834_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_7375_ = vec4<f32>(_e834_.x, _e3006_, _e834_.z, _e834_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_7375_ = vec4<f32>(_e834_.x, _e834_.y, _e3006_, _e834_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_7375_ = vec4<f32>(_e834_.x, _e834_.y, _e834_.z, _e3006_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e3029_ = phi_7375_;
                                                                let _e3030_ = bitcast<u32>(((_e1039_ - (_e908_ * _e2960_)) - _e2964_));
                                                                let _e3031_ = (_e3030_ & 2139095040u);
                                                                if (_e3031_ == 2139095040u) {
                                                                    phi_7386_ = true;
                                                                } else {
                                                                    phi_7386_ = (_e3031_ == 0u);
                                                                }
                                                                let _e3035_ = phi_7386_;
                                                                let _e3037_ = bitcast<f32>(select(_e3030_, 0u, _e3035_));
                                                                switch bitcast<i32>(_e846_) {
                                                                    case 0: {
                                                                        phi_7402_ = vec4<f32>(_e3037_, _e832_.y, _e832_.z, _e832_.w);
                                                                        break;
                                                                    }
                                                                    case 1: {
                                                                        phi_7402_ = vec4<f32>(_e832_.x, _e3037_, _e832_.z, _e832_.w);
                                                                        break;
                                                                    }
                                                                    case 2: {
                                                                        phi_7402_ = vec4<f32>(_e832_.x, _e832_.y, _e3037_, _e832_.w);
                                                                        break;
                                                                    }
                                                                    default: {
                                                                        phi_7402_ = vec4<f32>(_e832_.x, _e832_.y, _e832_.z, _e3037_);
                                                                        break;
                                                                    }
                                                                }
                                                                let _e3060_ = phi_7402_;
                                                                phi_7403_ = _e3060_;
                                                                phi_7404_ = _e3029_;
                                                                phi_7405_ = _e2998_;
                                                                phi_7406_ = _e2954_;
                                                                phi_7407_ = _e2923_;
                                                                phi_7408_ = _e2892_;
                                                            } else {
                                                                phi_7403_ = _e832_;
                                                                phi_7404_ = _e834_;
                                                                phi_7405_ = _e836_;
                                                                phi_7406_ = _e838_;
                                                                phi_7407_ = _e840_;
                                                                phi_7408_ = _e842_;
                                                            }
                                                            let _e3062_ = phi_7403_;
                                                            let _e3064_ = phi_7404_;
                                                            let _e3066_ = phi_7405_;
                                                            let _e3068_ = phi_7406_;
                                                            let _e3070_ = phi_7407_;
                                                            let _e3072_ = phi_7408_;
                                                            phi_9510_ = _e2671_;
                                                            phi_7409_ = _e2848_;
                                                            phi_7410_ = _e2824_;
                                                            phi_7411_ = _e2800_;
                                                            phi_7412_ = _e2776_;
                                                            phi_7413_ = _e3062_;
                                                            phi_7414_ = _e3064_;
                                                            phi_7415_ = _e3066_;
                                                            phi_7416_ = _e3068_;
                                                            phi_7417_ = _e3070_;
                                                            phi_7418_ = _e3072_;
                                                        }
                                                        let _e3393_ = phi_9510_;
                                                        let _e3395_ = phi_7409_;
                                                        let _e3397_ = phi_7410_;
                                                        let _e3399_ = phi_7411_;
                                                        let _e3401_ = phi_7412_;
                                                        let _e3403_ = phi_7413_;
                                                        let _e3405_ = phi_7414_;
                                                        let _e3407_ = phi_7415_;
                                                        let _e3409_ = phi_7416_;
                                                        let _e3411_ = phi_7417_;
                                                        let _e3413_ = phi_7418_;
                                                        phi_9509_ = _e3393_;
                                                        phi_7419_ = _e3395_;
                                                        phi_7420_ = _e3397_;
                                                        phi_7421_ = _e3399_;
                                                        phi_7422_ = _e3401_;
                                                        phi_7423_ = _e3403_;
                                                        phi_7424_ = _e3405_;
                                                        phi_7425_ = _e3407_;
                                                        phi_7426_ = _e3409_;
                                                        phi_7427_ = _e3411_;
                                                        phi_7428_ = _e3413_;
                                                    } else {
                                                        phi_9509_ = _e2446_;
                                                        phi_7419_ = _e2448_;
                                                        phi_7420_ = _e2450_;
                                                        phi_7421_ = _e2452_;
                                                        phi_7422_ = _e2454_;
                                                        phi_7423_ = _e2456_;
                                                        phi_7424_ = _e2458_;
                                                        phi_7425_ = _e2460_;
                                                        phi_7426_ = _e2462_;
                                                        phi_7427_ = _e2464_;
                                                        phi_7428_ = _e2466_;
                                                    }
                                                    let _e3415_ = phi_9509_;
                                                    let _e3417_ = phi_7419_;
                                                    let _e3419_ = phi_7420_;
                                                    let _e3421_ = phi_7421_;
                                                    let _e3423_ = phi_7422_;
                                                    let _e3425_ = phi_7423_;
                                                    let _e3427_ = phi_7424_;
                                                    let _e3429_ = phi_7425_;
                                                    let _e3431_ = phi_7426_;
                                                    let _e3433_ = phi_7427_;
                                                    let _e3435_ = phi_7428_;
                                                    phi_9508_ = _e3415_;
                                                    phi_2862_ = _e3417_;
                                                    phi_2865_ = _e3419_;
                                                    phi_2867_ = _e3421_;
                                                    phi_2869_ = _e3423_;
                                                    phi_2871_ = _e3425_;
                                                    phi_2873_ = _e3427_;
                                                    phi_2875_ = _e3429_;
                                                    phi_2877_ = _e3431_;
                                                    phi_2879_ = _e3433_;
                                                    phi_2881_ = _e3435_;
                                                    phi_2883_ = (_e844_ + 1u);
                                                } else {
                                                    phi_9508_ = _e822_;
                                                    phi_2862_ = vec4<f32>();
                                                    phi_2865_ = vec4<f32>();
                                                    phi_2867_ = vec4<f32>();
                                                    phi_2869_ = vec4<f32>();
                                                    phi_2871_ = vec4<f32>();
                                                    phi_2873_ = vec4<f32>();
                                                    phi_2875_ = vec4<f32>();
                                                    phi_2877_ = vec4<f32>();
                                                    phi_2879_ = vec4<f32>();
                                                    phi_2881_ = vec4<f32>();
                                                    phi_2883_ = u32();
                                                }
                                                let _e3438_ = phi_9508_;
                                                let _e3440_ = phi_2862_;
                                                let _e3442_ = phi_2865_;
                                                let _e3444_ = phi_2867_;
                                                let _e3446_ = phi_2869_;
                                                let _e3448_ = phi_2871_;
                                                let _e3450_ = phi_2873_;
                                                let _e3452_ = phi_2875_;
                                                let _e3454_ = phi_2877_;
                                                let _e3456_ = phi_2879_;
                                                let _e3458_ = phi_2881_;
                                                let _e3460_ = phi_2883_;
                                                phi_9097_ = _e3438_;
                                                phi_2861_ = _e3440_;
                                                phi_2864_ = _e3442_;
                                                phi_2866_ = _e3444_;
                                                phi_2868_ = _e3446_;
                                                phi_2870_ = _e3448_;
                                                phi_2872_ = _e3450_;
                                                phi_2874_ = _e3452_;
                                                phi_2876_ = _e3454_;
                                                phi_2878_ = _e3456_;
                                                phi_2880_ = _e3458_;
                                                phi_2882_ = _e3460_;
                                                phi_9507_ = _e3438_;
                                                if !(_e845_) {
                                                    break;
                                                }
                                            }
                                            let _e3463_ = phi_9507_;
                                            phi_9688_ = _e3463_;
                                            if _e3463_ {
                                                break;
                                            }
                                            if _e300_ {
                                                if (_e128_ == 2u) {
                                                    let _e4124_ = (_e483_ * _e130_);
                                                    let _e4125_ = (_e4124_ < _e92_);
                                                    if _e4125_ {
                                                        if _e4125_ {
                                                        } else {
                                                            phi_9688_ = true;
                                                            break;
                                                        }
                                                        let _e4129_ = local_22_;
                                                        outputs.member[_e4124_] = _e4129_;
                                                    }
                                                    let _e4130_ = (_e4124_ + 1u);
                                                    let _e4131_ = (_e4130_ < _e92_);
                                                    if _e4131_ {
                                                        if _e4131_ {
                                                        } else {
                                                            phi_9688_ = true;
                                                            break;
                                                        }
                                                        let _e4135_ = local_23_;
                                                        outputs.member[_e4130_] = _e4135_;
                                                    }
                                                    let _e4136_ = (_e4124_ + 2u);
                                                    let _e4137_ = (_e4136_ < _e92_);
                                                    if _e4137_ {
                                                        if _e4137_ {
                                                        } else {
                                                            phi_9688_ = true;
                                                            break;
                                                        }
                                                        let _e4141_ = local_24_;
                                                        outputs.member[_e4136_] = _e4141_;
                                                    }
                                                    if _e121_ {
                                                    } else {
                                                        let _e4142_ = (_e4124_ + 3u);
                                                        let _e4143_ = (_e4142_ < _e92_);
                                                        if _e4143_ {
                                                            if _e4143_ {
                                                            } else {
                                                                phi_9688_ = true;
                                                                break;
                                                            }
                                                            let _e4147_ = local_25_;
                                                            outputs.member[_e4142_] = _e4147_;
                                                        }
                                                        let _e4148_ = (_e4124_ + 4u);
                                                        let _e4149_ = (_e4148_ < _e92_);
                                                        if _e4149_ {
                                                            if _e4149_ {
                                                            } else {
                                                                phi_9688_ = true;
                                                                break;
                                                            }
                                                            let _e4153_ = local_26_;
                                                            outputs.member[_e4148_] = _e4153_;
                                                        }
                                                        let _e4154_ = (_e4124_ + 5u);
                                                        let _e4155_ = (_e4154_ < _e92_);
                                                        if _e4155_ {
                                                            if _e4155_ {
                                                            } else {
                                                                phi_9688_ = true;
                                                                break;
                                                            }
                                                            let _e4159_ = local_27_;
                                                            outputs.member[_e4154_] = _e4159_;
                                                        }
                                                    }
                                                } else {
                                                    let _e3479_ = local;
                                                    let _e3484_ = local_1_;
                                                    let _e3489_ = local_2_;
                                                    let _e3494_ = local_3_;
                                                    let _e3503_ = local_4_;
                                                    let _e3508_ = local_5_;
                                                    let _e3513_ = local_6_;
                                                    let _e3518_ = local_7_;
                                                    let _e3525_ = bitcast<u32>((((_e187_.x * _e745_.member.x) + (_e173_.x * _e3479_.x)) + (_e180_.x * _e3503_.x)));
                                                    let _e3526_ = (_e3525_ & 2139095040u);
                                                    if (_e3526_ == 2139095040u) {
                                                        phi_7560_ = true;
                                                    } else {
                                                        phi_7560_ = (_e3526_ == 0u);
                                                    }
                                                    let _e3530_ = phi_7560_;
                                                    let _e3532_ = bitcast<f32>(select(_e3525_, 0u, _e3530_));
                                                    let _e3533_ = bitcast<u32>((((_e187_.y * _e745_.member.y) + (_e173_.y * _e3484_.y)) + (_e180_.y * _e3508_.y)));
                                                    let _e3534_ = (_e3533_ & 2139095040u);
                                                    if (_e3534_ == 2139095040u) {
                                                        phi_7576_ = true;
                                                    } else {
                                                        phi_7576_ = (_e3534_ == 0u);
                                                    }
                                                    let _e3538_ = phi_7576_;
                                                    let _e3540_ = bitcast<f32>(select(_e3533_, 0u, _e3538_));
                                                    let _e3541_ = bitcast<u32>((((_e187_.z * _e745_.member.z) + (_e173_.z * _e3489_.z)) + (_e180_.z * _e3513_.z)));
                                                    let _e3542_ = (_e3541_ & 2139095040u);
                                                    if (_e3542_ == 2139095040u) {
                                                        phi_7592_ = true;
                                                    } else {
                                                        phi_7592_ = (_e3542_ == 0u);
                                                    }
                                                    let _e3546_ = phi_7592_;
                                                    let _e3548_ = bitcast<f32>(select(_e3541_, 0u, _e3546_));
                                                    let _e3549_ = bitcast<u32>((((_e187_.w * _e745_.member.w) + (_e173_.w * _e3494_.w)) + (_e180_.w * _e3518_.w)));
                                                    let _e3550_ = (_e3549_ & 2139095040u);
                                                    if (_e3550_ == 2139095040u) {
                                                        phi_7608_ = true;
                                                    } else {
                                                        phi_7608_ = (_e3550_ == 0u);
                                                    }
                                                    let _e3554_ = phi_7608_;
                                                    let _e3556_ = bitcast<f32>(select(_e3549_, 0u, _e3554_));
                                                    let _e3557_ = (_e483_ * _e129_);
                                                    if _e121_ {
                                                        let _e3976_ = bitcast<u32>(_e3532_);
                                                        let _e3977_ = (_e3976_ & 2139095040u);
                                                        if (_e3977_ == 2139095040u) {
                                                            phi_7628_ = true;
                                                        } else {
                                                            phi_7628_ = (_e3977_ == 0u);
                                                        }
                                                        let _e3981_ = phi_7628_;
                                                        let _e3983_ = bitcast<f32>(select(_e3976_, 0u, _e3981_));
                                                        let _e3984_ = bitcast<u32>(_e3540_);
                                                        let _e3985_ = (_e3984_ & 2139095040u);
                                                        if (_e3985_ == 2139095040u) {
                                                            phi_7644_ = true;
                                                        } else {
                                                            phi_7644_ = (_e3985_ == 0u);
                                                        }
                                                        let _e3989_ = phi_7644_;
                                                        let _e3991_ = bitcast<f32>(select(_e3984_, 0u, _e3989_));
                                                        let _e3992_ = bitcast<u32>(_e3548_);
                                                        let _e3993_ = (_e3992_ & 2139095040u);
                                                        if (_e3993_ == 2139095040u) {
                                                            phi_7660_ = true;
                                                        } else {
                                                            phi_7660_ = (_e3993_ == 0u);
                                                        }
                                                        let _e3997_ = phi_7660_;
                                                        let _e3999_ = bitcast<f32>(select(_e3992_, 0u, _e3997_));
                                                        let _e4000_ = bitcast<u32>(_e3556_);
                                                        let _e4001_ = (_e4000_ & 2139095040u);
                                                        if (_e4001_ == 2139095040u) {
                                                            phi_7676_ = true;
                                                        } else {
                                                            phi_7676_ = (_e4001_ == 0u);
                                                        }
                                                        let _e4005_ = phi_7676_;
                                                        let _e4007_ = bitcast<f32>(select(_e4000_, 0u, _e4005_));
                                                        let _e4052_ = bitcast<u32>((((_e194_.x * _e3983_) + (_e201_.x * _e3991_)) + ((_e208_.x * _e3999_) + (_e215_.x * _e4007_))));
                                                        let _e4053_ = (_e4052_ & 2139095040u);
                                                        if (_e4053_ == 2139095040u) {
                                                            phi_7736_ = true;
                                                        } else {
                                                            phi_7736_ = (_e4053_ == 0u);
                                                        }
                                                        let _e4057_ = phi_7736_;
                                                        let _e4060_ = bitcast<u32>((((_e194_.y * _e3983_) + (_e201_.y * _e3991_)) + ((_e208_.y * _e3999_) + (_e215_.y * _e4007_))));
                                                        let _e4061_ = (_e4060_ & 2139095040u);
                                                        if (_e4061_ == 2139095040u) {
                                                            phi_7752_ = true;
                                                        } else {
                                                            phi_7752_ = (_e4061_ == 0u);
                                                        }
                                                        let _e4065_ = phi_7752_;
                                                        let _e4068_ = bitcast<u32>((((_e194_.z * _e3983_) + (_e201_.z * _e3991_)) + ((_e208_.z * _e3999_) + (_e215_.z * _e4007_))));
                                                        let _e4069_ = (_e4068_ & 2139095040u);
                                                        if (_e4069_ == 2139095040u) {
                                                            phi_7768_ = true;
                                                        } else {
                                                            phi_7768_ = (_e4069_ == 0u);
                                                        }
                                                        let _e4073_ = phi_7768_;
                                                        let _e4076_ = bitcast<u32>((((_e194_.w * _e3983_) + (_e201_.w * _e3991_)) + ((_e208_.w * _e3999_) + (_e215_.w * _e4007_))));
                                                        let _e4077_ = (_e4076_ & 2139095040u);
                                                        if (_e4077_ == 2139095040u) {
                                                            phi_7784_ = true;
                                                        } else {
                                                            phi_7784_ = (_e4077_ == 0u);
                                                        }
                                                        let _e4081_ = phi_7784_;
                                                        let _e4085_ = (_e3557_ < _e92_);
                                                        if _e4085_ {
                                                            if _e4085_ {
                                                            } else {
                                                                phi_9688_ = true;
                                                                break;
                                                            }
                                                            outputs.member[_e3557_] = vec4<f32>(bitcast<f32>(select(_e4052_, 0u, _e4057_)), bitcast<f32>(select(_e4060_, 0u, _e4065_)), bitcast<f32>(select(_e4068_, 0u, _e4073_)), bitcast<f32>(select(_e4076_, 0u, _e4081_)));
                                                        }
                                                    } else {
                                                        let _e3567_ = local_8_;
                                                        let _e3571_ = local_9_;
                                                        let _e3575_ = local_10_;
                                                        let _e3579_ = local_11_;
                                                        let _e3587_ = local_12_;
                                                        let _e3591_ = local_13_;
                                                        let _e3595_ = local_14_;
                                                        let _e3599_ = local_15_;
                                                        let _e3606_ = bitcast<u32>((((_e187_.x * _e745_.member_1_.x) + (_e173_.x * _e3567_.x)) + (_e180_.x * _e3587_.x)));
                                                        let _e3607_ = (_e3606_ & 2139095040u);
                                                        if (_e3607_ == 2139095040u) {
                                                            phi_7855_ = true;
                                                        } else {
                                                            phi_7855_ = (_e3607_ == 0u);
                                                        }
                                                        let _e3611_ = phi_7855_;
                                                        let _e3614_ = bitcast<u32>((((_e187_.y * _e745_.member_1_.y) + (_e173_.y * _e3571_.y)) + (_e180_.y * _e3591_.y)));
                                                        let _e3615_ = (_e3614_ & 2139095040u);
                                                        if (_e3615_ == 2139095040u) {
                                                            phi_7871_ = true;
                                                        } else {
                                                            phi_7871_ = (_e3615_ == 0u);
                                                        }
                                                        let _e3619_ = phi_7871_;
                                                        let _e3622_ = bitcast<u32>((((_e187_.z * _e745_.member_1_.z) + (_e173_.z * _e3575_.z)) + (_e180_.z * _e3595_.z)));
                                                        let _e3623_ = (_e3622_ & 2139095040u);
                                                        if (_e3623_ == 2139095040u) {
                                                            phi_7887_ = true;
                                                        } else {
                                                            phi_7887_ = (_e3623_ == 0u);
                                                        }
                                                        let _e3627_ = phi_7887_;
                                                        let _e3630_ = bitcast<u32>((((_e187_.w * _e745_.member_1_.w) + (_e173_.w * _e3579_.w)) + (_e180_.w * _e3599_.w)));
                                                        let _e3631_ = (_e3630_ & 2139095040u);
                                                        if (_e3631_ == 2139095040u) {
                                                            phi_7903_ = true;
                                                        } else {
                                                            phi_7903_ = (_e3631_ == 0u);
                                                        }
                                                        let _e3635_ = phi_7903_;
                                                        let _e3638_ = bitcast<u32>(_e3532_);
                                                        let _e3639_ = (_e3638_ & 2139095040u);
                                                        if (_e3639_ == 2139095040u) {
                                                            phi_7919_ = true;
                                                        } else {
                                                            phi_7919_ = (_e3639_ == 0u);
                                                        }
                                                        let _e3643_ = phi_7919_;
                                                        let _e3645_ = bitcast<f32>(select(_e3638_, 0u, _e3643_));
                                                        let _e3646_ = bitcast<u32>(_e3540_);
                                                        let _e3647_ = (_e3646_ & 2139095040u);
                                                        if (_e3647_ == 2139095040u) {
                                                            phi_7935_ = true;
                                                        } else {
                                                            phi_7935_ = (_e3647_ == 0u);
                                                        }
                                                        let _e3651_ = phi_7935_;
                                                        let _e3653_ = bitcast<f32>(select(_e3646_, 0u, _e3651_));
                                                        let _e3654_ = bitcast<u32>(_e3548_);
                                                        let _e3655_ = (_e3654_ & 2139095040u);
                                                        if (_e3655_ == 2139095040u) {
                                                            phi_7951_ = true;
                                                        } else {
                                                            phi_7951_ = (_e3655_ == 0u);
                                                        }
                                                        let _e3659_ = phi_7951_;
                                                        let _e3661_ = bitcast<f32>(select(_e3654_, 0u, _e3659_));
                                                        let _e3662_ = bitcast<u32>(_e3556_);
                                                        let _e3663_ = (_e3662_ & 2139095040u);
                                                        if (_e3663_ == 2139095040u) {
                                                            phi_7967_ = true;
                                                        } else {
                                                            phi_7967_ = (_e3663_ == 0u);
                                                        }
                                                        let _e3667_ = phi_7967_;
                                                        let _e3669_ = bitcast<f32>(select(_e3662_, 0u, _e3667_));
                                                        let _e3714_ = bitcast<u32>((((_e194_.x * _e3645_) + (_e201_.x * _e3653_)) + ((_e208_.x * _e3661_) + (_e215_.x * _e3669_))));
                                                        let _e3715_ = (_e3714_ & 2139095040u);
                                                        if (_e3715_ == 2139095040u) {
                                                            phi_8027_ = true;
                                                        } else {
                                                            phi_8027_ = (_e3715_ == 0u);
                                                        }
                                                        let _e3719_ = phi_8027_;
                                                        let _e3721_ = bitcast<f32>(select(_e3714_, 0u, _e3719_));
                                                        let _e3722_ = bitcast<u32>((((_e194_.y * _e3645_) + (_e201_.y * _e3653_)) + ((_e208_.y * _e3661_) + (_e215_.y * _e3669_))));
                                                        let _e3723_ = (_e3722_ & 2139095040u);
                                                        if (_e3723_ == 2139095040u) {
                                                            phi_8043_ = true;
                                                        } else {
                                                            phi_8043_ = (_e3723_ == 0u);
                                                        }
                                                        let _e3727_ = phi_8043_;
                                                        let _e3729_ = bitcast<f32>(select(_e3722_, 0u, _e3727_));
                                                        let _e3730_ = bitcast<u32>((((_e194_.z * _e3645_) + (_e201_.z * _e3653_)) + ((_e208_.z * _e3661_) + (_e215_.z * _e3669_))));
                                                        let _e3731_ = (_e3730_ & 2139095040u);
                                                        if (_e3731_ == 2139095040u) {
                                                            phi_8059_ = true;
                                                        } else {
                                                            phi_8059_ = (_e3731_ == 0u);
                                                        }
                                                        let _e3735_ = phi_8059_;
                                                        let _e3737_ = bitcast<f32>(select(_e3730_, 0u, _e3735_));
                                                        let _e3738_ = bitcast<u32>((((_e194_.w * _e3645_) + (_e201_.w * _e3653_)) + ((_e208_.w * _e3661_) + (_e215_.w * _e3669_))));
                                                        let _e3739_ = (_e3738_ & 2139095040u);
                                                        if (_e3739_ == 2139095040u) {
                                                            phi_8075_ = true;
                                                        } else {
                                                            phi_8075_ = (_e3739_ == 0u);
                                                        }
                                                        let _e3743_ = phi_8075_;
                                                        let _e3745_ = bitcast<f32>(select(_e3738_, 0u, _e3743_));
                                                        let _e3747_ = bitcast<u32>(bitcast<f32>(select(_e3606_, 0u, _e3611_)));
                                                        let _e3748_ = (_e3747_ & 2139095040u);
                                                        if (_e3748_ == 2139095040u) {
                                                            phi_8092_ = true;
                                                        } else {
                                                            phi_8092_ = (_e3748_ == 0u);
                                                        }
                                                        let _e3752_ = phi_8092_;
                                                        let _e3754_ = bitcast<f32>(select(_e3747_, 0u, _e3752_));
                                                        let _e3755_ = bitcast<u32>(bitcast<f32>(select(_e3614_, 0u, _e3619_)));
                                                        let _e3756_ = (_e3755_ & 2139095040u);
                                                        if (_e3756_ == 2139095040u) {
                                                            phi_8108_ = true;
                                                        } else {
                                                            phi_8108_ = (_e3756_ == 0u);
                                                        }
                                                        let _e3760_ = phi_8108_;
                                                        let _e3762_ = bitcast<f32>(select(_e3755_, 0u, _e3760_));
                                                        let _e3763_ = bitcast<u32>(bitcast<f32>(select(_e3622_, 0u, _e3627_)));
                                                        let _e3764_ = (_e3763_ & 2139095040u);
                                                        if (_e3764_ == 2139095040u) {
                                                            phi_8124_ = true;
                                                        } else {
                                                            phi_8124_ = (_e3764_ == 0u);
                                                        }
                                                        let _e3768_ = phi_8124_;
                                                        let _e3770_ = bitcast<f32>(select(_e3763_, 0u, _e3768_));
                                                        let _e3771_ = bitcast<u32>(bitcast<f32>(select(_e3630_, 0u, _e3635_)));
                                                        let _e3772_ = (_e3771_ & 2139095040u);
                                                        if (_e3772_ == 2139095040u) {
                                                            phi_8140_ = true;
                                                        } else {
                                                            phi_8140_ = (_e3772_ == 0u);
                                                        }
                                                        let _e3776_ = phi_8140_;
                                                        let _e3778_ = bitcast<f32>(select(_e3771_, 0u, _e3776_));
                                                        let _e3807_ = bitcast<u32>((((_e194_.x * _e3754_) + (_e201_.x * _e3762_)) + ((_e208_.x * _e3770_) + (_e215_.x * _e3778_))));
                                                        let _e3808_ = (_e3807_ & 2139095040u);
                                                        if (_e3808_ == 2139095040u) {
                                                            phi_8200_ = true;
                                                        } else {
                                                            phi_8200_ = (_e3808_ == 0u);
                                                        }
                                                        let _e3812_ = phi_8200_;
                                                        let _e3814_ = bitcast<f32>(select(_e3807_, 0u, _e3812_));
                                                        let _e3815_ = bitcast<u32>((((_e194_.y * _e3754_) + (_e201_.y * _e3762_)) + ((_e208_.y * _e3770_) + (_e215_.y * _e3778_))));
                                                        let _e3816_ = (_e3815_ & 2139095040u);
                                                        if (_e3816_ == 2139095040u) {
                                                            phi_8216_ = true;
                                                        } else {
                                                            phi_8216_ = (_e3816_ == 0u);
                                                        }
                                                        let _e3820_ = phi_8216_;
                                                        let _e3822_ = bitcast<f32>(select(_e3815_, 0u, _e3820_));
                                                        let _e3823_ = bitcast<u32>((((_e194_.z * _e3754_) + (_e201_.z * _e3762_)) + ((_e208_.z * _e3770_) + (_e215_.z * _e3778_))));
                                                        let _e3824_ = (_e3823_ & 2139095040u);
                                                        if (_e3824_ == 2139095040u) {
                                                            phi_8232_ = true;
                                                        } else {
                                                            phi_8232_ = (_e3824_ == 0u);
                                                        }
                                                        let _e3828_ = phi_8232_;
                                                        let _e3830_ = bitcast<f32>(select(_e3823_, 0u, _e3828_));
                                                        let _e3831_ = bitcast<u32>((((_e194_.w * _e3754_) + (_e201_.w * _e3762_)) + ((_e208_.w * _e3770_) + (_e215_.w * _e3778_))));
                                                        let _e3832_ = (_e3831_ & 2139095040u);
                                                        if (_e3832_ == 2139095040u) {
                                                            phi_8248_ = true;
                                                        } else {
                                                            phi_8248_ = (_e3832_ == 0u);
                                                        }
                                                        let _e3836_ = phi_8248_;
                                                        let _e3838_ = bitcast<f32>(select(_e3831_, 0u, _e3836_));
                                                        let _e3840_ = bitcast<u32>(_e222_.x);
                                                        let _e3841_ = (_e3840_ & 2139095040u);
                                                        let _e3842_ = (_e3841_ == 2139095040u);
                                                        if _e3842_ {
                                                            if ((_e3840_ & 2147483647u) > 2139095040u) {
                                                                phi_8320_ = 0f;
                                                            } else {
                                                                if ((_e3840_ & 2147483648u) == 0u) {
                                                                    phi_8319_ = 2f;
                                                                } else {
                                                                    phi_8319_ = 0f;
                                                                }
                                                                let _e3859_ = phi_8319_;
                                                                phi_8320_ = _e3859_;
                                                            }
                                                            let _e3861_ = phi_8320_;
                                                            phi_8379_ = _e3861_;
                                                        } else {
                                                            if (_e222_.x < 0f) {
                                                                phi_8378_ = 0f;
                                                            } else {
                                                                if (_e222_.x > 2f) {
                                                                    phi_8377_ = 2f;
                                                                } else {
                                                                    if _e3842_ {
                                                                        phi_8371_ = true;
                                                                    } else {
                                                                        phi_8371_ = (_e3841_ == 0u);
                                                                    }
                                                                    let _e3847_ = phi_8371_;
                                                                    phi_8377_ = bitcast<f32>(select(_e3840_, 0u, _e3847_));
                                                                }
                                                                let _e3851_ = phi_8377_;
                                                                phi_8378_ = _e3851_;
                                                            }
                                                            let _e3853_ = phi_8378_;
                                                            phi_8379_ = _e3853_;
                                                        }
                                                        let _e3863_ = phi_8379_;
                                                        if (_e3863_ <= 0f) {
                                                            phi_8548_ = type_20_(vec4<f32>(_e3721_, _e3729_, _e3737_, _e3745_), vec4<f32>(_e3814_, _e3822_, _e3830_, _e3838_));
                                                        } else {
                                                            let _e3869_ = ((_e3721_ + _e3814_) * 0.5f);
                                                            let _e3870_ = ((_e3729_ + _e3822_) * 0.5f);
                                                            let _e3871_ = ((_e3737_ + _e3830_) * 0.5f);
                                                            let _e3872_ = ((_e3745_ + _e3838_) * 0.5f);
                                                            let _e3885_ = bitcast<u32>((_e3721_ + ((_e3869_ - _e3721_) * _e3863_)));
                                                            let _e3886_ = (_e3885_ & 2139095040u);
                                                            if (_e3886_ == 2139095040u) {
                                                                phi_8415_ = true;
                                                            } else {
                                                                phi_8415_ = (_e3886_ == 0u);
                                                            }
                                                            let _e3890_ = phi_8415_;
                                                            let _e3893_ = bitcast<u32>((_e3729_ + ((_e3870_ - _e3729_) * _e3863_)));
                                                            let _e3894_ = (_e3893_ & 2139095040u);
                                                            if (_e3894_ == 2139095040u) {
                                                                phi_8431_ = true;
                                                            } else {
                                                                phi_8431_ = (_e3894_ == 0u);
                                                            }
                                                            let _e3898_ = phi_8431_;
                                                            let _e3901_ = bitcast<u32>((_e3737_ + ((_e3871_ - _e3737_) * _e3863_)));
                                                            let _e3902_ = (_e3901_ & 2139095040u);
                                                            if (_e3902_ == 2139095040u) {
                                                                phi_8447_ = true;
                                                            } else {
                                                                phi_8447_ = (_e3902_ == 0u);
                                                            }
                                                            let _e3906_ = phi_8447_;
                                                            let _e3909_ = bitcast<u32>((_e3745_ + ((_e3872_ - _e3745_) * _e3863_)));
                                                            let _e3910_ = (_e3909_ & 2139095040u);
                                                            if (_e3910_ == 2139095040u) {
                                                                phi_8463_ = true;
                                                            } else {
                                                                phi_8463_ = (_e3910_ == 0u);
                                                            }
                                                            let _e3914_ = phi_8463_;
                                                            let _e3930_ = bitcast<u32>((_e3814_ + ((_e3869_ - _e3814_) * _e3863_)));
                                                            let _e3931_ = (_e3930_ & 2139095040u);
                                                            if (_e3931_ == 2139095040u) {
                                                                phi_8492_ = true;
                                                            } else {
                                                                phi_8492_ = (_e3931_ == 0u);
                                                            }
                                                            let _e3935_ = phi_8492_;
                                                            let _e3938_ = bitcast<u32>((_e3822_ + ((_e3870_ - _e3822_) * _e3863_)));
                                                            let _e3939_ = (_e3938_ & 2139095040u);
                                                            if (_e3939_ == 2139095040u) {
                                                                phi_8508_ = true;
                                                            } else {
                                                                phi_8508_ = (_e3939_ == 0u);
                                                            }
                                                            let _e3943_ = phi_8508_;
                                                            let _e3946_ = bitcast<u32>((_e3830_ + ((_e3871_ - _e3830_) * _e3863_)));
                                                            let _e3947_ = (_e3946_ & 2139095040u);
                                                            if (_e3947_ == 2139095040u) {
                                                                phi_8524_ = true;
                                                            } else {
                                                                phi_8524_ = (_e3947_ == 0u);
                                                            }
                                                            let _e3951_ = phi_8524_;
                                                            let _e3954_ = bitcast<u32>((_e3838_ + ((_e3872_ - _e3838_) * _e3863_)));
                                                            let _e3955_ = (_e3954_ & 2139095040u);
                                                            if (_e3955_ == 2139095040u) {
                                                                phi_8540_ = true;
                                                            } else {
                                                                phi_8540_ = (_e3955_ == 0u);
                                                            }
                                                            let _e3959_ = phi_8540_;
                                                            phi_8548_ = type_20_(vec4<f32>(bitcast<f32>(select(_e3885_, 0u, _e3890_)), bitcast<f32>(select(_e3893_, 0u, _e3898_)), bitcast<f32>(select(_e3901_, 0u, _e3906_)), bitcast<f32>(select(_e3909_, 0u, _e3914_))), vec4<f32>(bitcast<f32>(select(_e3930_, 0u, _e3935_)), bitcast<f32>(select(_e3938_, 0u, _e3943_)), bitcast<f32>(select(_e3946_, 0u, _e3951_)), bitcast<f32>(select(_e3954_, 0u, _e3959_))));
                                                        }
                                                        let _e3966_ = phi_8548_;
                                                        let _e3969_ = (_e3557_ < _e92_);
                                                        if _e3969_ {
                                                            if _e3969_ {
                                                            } else {
                                                                phi_9688_ = true;
                                                                break;
                                                            }
                                                            outputs.member[_e3557_] = _e3966_.member;
                                                        }
                                                        let _e3972_ = (_e3557_ + 1u);
                                                        let _e3973_ = (_e3972_ < _e92_);
                                                        if _e3973_ {
                                                            if _e3973_ {
                                                            } else {
                                                                phi_9688_ = true;
                                                                break;
                                                            }
                                                            outputs.member[_e3972_] = _e3966_.member_1_;
                                                        }
                                                    }
                                                    if ((_e119_ & 2u) != 0u) {
                                                        let _e4088_ = (_e483_ * _e130_);
                                                        let _e4089_ = (_e4088_ < _e94_);
                                                        if _e4089_ {
                                                            if _e4089_ {
                                                            } else {
                                                                phi_9688_ = true;
                                                                break;
                                                            }
                                                            let _e4093_ = local_16_;
                                                            aux_outputs.member[_e4088_] = _e4093_;
                                                        }
                                                        let _e4094_ = (_e4088_ + 1u);
                                                        let _e4095_ = (_e4094_ < _e94_);
                                                        if _e4095_ {
                                                            if _e4095_ {
                                                            } else {
                                                                phi_9688_ = true;
                                                                break;
                                                            }
                                                            let _e4099_ = local_17_;
                                                            aux_outputs.member[_e4094_] = _e4099_;
                                                        }
                                                        let _e4100_ = (_e4088_ + 2u);
                                                        let _e4101_ = (_e4100_ < _e94_);
                                                        if _e4101_ {
                                                            if _e4101_ {
                                                            } else {
                                                                phi_9688_ = true;
                                                                break;
                                                            }
                                                            let _e4105_ = local_18_;
                                                            aux_outputs.member[_e4100_] = _e4105_;
                                                        }
                                                        if _e121_ {
                                                        } else {
                                                            let _e4106_ = (_e4088_ + 3u);
                                                            let _e4107_ = (_e4106_ < _e94_);
                                                            if _e4107_ {
                                                                if _e4107_ {
                                                                } else {
                                                                    phi_9688_ = true;
                                                                    break;
                                                                }
                                                                let _e4111_ = local_19_;
                                                                aux_outputs.member[_e4106_] = _e4111_;
                                                            }
                                                            let _e4112_ = (_e4088_ + 4u);
                                                            let _e4113_ = (_e4112_ < _e94_);
                                                            if _e4113_ {
                                                                if _e4113_ {
                                                                } else {
                                                                    phi_9688_ = true;
                                                                    break;
                                                                }
                                                                let _e4117_ = local_20_;
                                                                aux_outputs.member[_e4112_] = _e4117_;
                                                            }
                                                            let _e4118_ = (_e4088_ + 5u);
                                                            let _e4119_ = (_e4118_ < _e94_);
                                                            if _e4119_ {
                                                                if _e4119_ {
                                                                } else {
                                                                    phi_9688_ = true;
                                                                    break;
                                                                }
                                                                let _e4123_ = local_21_;
                                                                aux_outputs.member[_e4118_] = _e4123_;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                            phi_9690_ = _e3463_;
                                            let _e6139_ = local_51_;
                                            phi_8644_ = _e6139_;
                                            let _e6144_ = local_53_;
                                            phi_8645_ = _e6144_;
                                            let _e6149_ = local_55_;
                                            phi_8646_ = _e6149_;
                                            let _e6154_ = local_57_;
                                            phi_8647_ = _e6154_;
                                        }
                                        let _e5217_ = phi_9690_;
                                        let _e5219_ = phi_8644_;
                                        let _e5221_ = phi_8645_;
                                        let _e5223_ = phi_8646_;
                                        let _e5225_ = phi_8647_;
                                        phi_9689_ = _e5217_;
                                        phi_446_ = _e5219_;
                                        phi_449_ = _e5221_;
                                        phi_451_ = _e5223_;
                                        phi_453_ = _e5225_;
                                        phi_455_ = (_e296_ + 1u);
                                    } else {
                                        phi_9689_ = _e286_;
                                        phi_446_ = vec4<f32>();
                                        phi_449_ = vec4<f32>();
                                        phi_451_ = vec4<f32>();
                                        phi_453_ = vec4<f32>();
                                        phi_455_ = u32();
                                    }
                                    let _e5228_ = phi_9689_;
                                    let _e5230_ = phi_446_;
                                    let _e5232_ = phi_449_;
                                    let _e5234_ = phi_451_;
                                    let _e5236_ = phi_453_;
                                    let _e5238_ = phi_455_;
                                    phi_9142_ = _e5228_;
                                    phi_445_ = _e5230_;
                                    phi_448_ = _e5232_;
                                    phi_450_ = _e5234_;
                                    phi_452_ = _e5236_;
                                    phi_454_ = _e5238_;
                                    phi_9688_ = _e5228_;
                                    if !(_e297_) {
                                        break;
                                    }
                                }
                                let _e5241_ = phi_9688_;
                                if _e5241_ {
                                    break;
                                }
                                if (_e96_ == 0u) {
                                    let _e5244_ = (_e240_ + (_e255_ * 4u));
                                    let _e5246_ = local_34_;
                                    let _e5248_ = bitcast<u32>(_e5246_.x);
                                    let _e5249_ = (_e5248_ & 2139095040u);
                                    if (_e5249_ == 2139095040u) {
                                        phi_8666_ = true;
                                    } else {
                                        phi_8666_ = (_e5249_ == 0u);
                                    }
                                    let _e5253_ = phi_8666_;
                                    let _e5257_ = local_35_;
                                    let _e5259_ = bitcast<u32>(_e5257_.y);
                                    let _e5260_ = (_e5259_ & 2139095040u);
                                    if (_e5260_ == 2139095040u) {
                                        phi_8683_ = true;
                                    } else {
                                        phi_8683_ = (_e5260_ == 0u);
                                    }
                                    let _e5264_ = phi_8683_;
                                    let _e5268_ = local_36_;
                                    let _e5270_ = bitcast<u32>(_e5268_.z);
                                    let _e5271_ = (_e5270_ & 2139095040u);
                                    if (_e5271_ == 2139095040u) {
                                        phi_8700_ = true;
                                    } else {
                                        phi_8700_ = (_e5271_ == 0u);
                                    }
                                    let _e5275_ = phi_8700_;
                                    let _e5279_ = local_37_;
                                    let _e5281_ = bitcast<u32>(_e5279_.w);
                                    let _e5282_ = (_e5281_ & 2139095040u);
                                    if (_e5282_ == 2139095040u) {
                                        phi_8717_ = true;
                                    } else {
                                        phi_8717_ = (_e5282_ == 0u);
                                    }
                                    let _e5286_ = phi_8717_;
                                    let _e5290_ = (_e5244_ < _e90_);
                                    if _e5290_ {
                                        if _e5290_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e5244_] = vec4<f32>(bitcast<f32>(select(_e5248_, 0u, _e5253_)), bitcast<f32>(select(_e5259_, 0u, _e5264_)), bitcast<f32>(select(_e5270_, 0u, _e5275_)), bitcast<f32>(select(_e5281_, 0u, _e5286_)));
                                    }
                                    let _e5293_ = (_e5244_ + 1u);
                                    let _e5295_ = local_38_;
                                    let _e5297_ = bitcast<u32>(_e5295_.x);
                                    let _e5298_ = (_e5297_ & 2139095040u);
                                    if (_e5298_ == 2139095040u) {
                                        phi_8746_ = true;
                                    } else {
                                        phi_8746_ = (_e5298_ == 0u);
                                    }
                                    let _e5302_ = phi_8746_;
                                    let _e5306_ = local_39_;
                                    let _e5308_ = bitcast<u32>(_e5306_.y);
                                    let _e5309_ = (_e5308_ & 2139095040u);
                                    if (_e5309_ == 2139095040u) {
                                        phi_8763_ = true;
                                    } else {
                                        phi_8763_ = (_e5309_ == 0u);
                                    }
                                    let _e5313_ = phi_8763_;
                                    let _e5317_ = local_40_;
                                    let _e5319_ = bitcast<u32>(_e5317_.z);
                                    let _e5320_ = (_e5319_ & 2139095040u);
                                    if (_e5320_ == 2139095040u) {
                                        phi_8780_ = true;
                                    } else {
                                        phi_8780_ = (_e5320_ == 0u);
                                    }
                                    let _e5324_ = phi_8780_;
                                    let _e5328_ = local_41_;
                                    let _e5330_ = bitcast<u32>(_e5328_.w);
                                    let _e5331_ = (_e5330_ & 2139095040u);
                                    if (_e5331_ == 2139095040u) {
                                        phi_8797_ = true;
                                    } else {
                                        phi_8797_ = (_e5331_ == 0u);
                                    }
                                    let _e5335_ = phi_8797_;
                                    let _e5339_ = (_e5293_ < _e90_);
                                    if _e5339_ {
                                        if _e5339_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e5293_] = vec4<f32>(bitcast<f32>(select(_e5297_, 0u, _e5302_)), bitcast<f32>(select(_e5308_, 0u, _e5313_)), bitcast<f32>(select(_e5319_, 0u, _e5324_)), bitcast<f32>(select(_e5330_, 0u, _e5335_)));
                                    }
                                    if _e121_ {
                                        let _e5440_ = (_e5244_ + 2u);
                                        let _e5441_ = (_e5440_ < _e90_);
                                        if _e5441_ {
                                            if _e5441_ {
                                            } else {
                                                break;
                                            }
                                            tile_checkpoints.member[_e5440_] = vec4<f32>(0f, 0f, 0f, 0f);
                                        }
                                        let _e5444_ = (_e5244_ + 3u);
                                        let _e5445_ = (_e5444_ < _e90_);
                                        if _e5445_ {
                                            if _e5445_ {
                                            } else {
                                                break;
                                            }
                                            tile_checkpoints.member[_e5444_] = vec4<f32>(0f, 0f, 0f, 0f);
                                        }
                                    } else {
                                        let _e5342_ = (_e5244_ + 2u);
                                        let _e5344_ = local_42_;
                                        let _e5346_ = bitcast<u32>(_e5344_.x);
                                        let _e5347_ = (_e5346_ & 2139095040u);
                                        if (_e5347_ == 2139095040u) {
                                            phi_8851_ = true;
                                        } else {
                                            phi_8851_ = (_e5347_ == 0u);
                                        }
                                        let _e5351_ = phi_8851_;
                                        let _e5355_ = local_43_;
                                        let _e5357_ = bitcast<u32>(_e5355_.y);
                                        let _e5358_ = (_e5357_ & 2139095040u);
                                        if (_e5358_ == 2139095040u) {
                                            phi_8868_ = true;
                                        } else {
                                            phi_8868_ = (_e5358_ == 0u);
                                        }
                                        let _e5362_ = phi_8868_;
                                        let _e5366_ = local_44_;
                                        let _e5368_ = bitcast<u32>(_e5366_.z);
                                        let _e5369_ = (_e5368_ & 2139095040u);
                                        if (_e5369_ == 2139095040u) {
                                            phi_8885_ = true;
                                        } else {
                                            phi_8885_ = (_e5369_ == 0u);
                                        }
                                        let _e5373_ = phi_8885_;
                                        let _e5377_ = local_45_;
                                        let _e5379_ = bitcast<u32>(_e5377_.w);
                                        let _e5380_ = (_e5379_ & 2139095040u);
                                        if (_e5380_ == 2139095040u) {
                                            phi_8902_ = true;
                                        } else {
                                            phi_8902_ = (_e5380_ == 0u);
                                        }
                                        let _e5384_ = phi_8902_;
                                        let _e5388_ = (_e5342_ < _e90_);
                                        if _e5388_ {
                                            if _e5388_ {
                                            } else {
                                                break;
                                            }
                                            tile_checkpoints.member[_e5342_] = vec4<f32>(bitcast<f32>(select(_e5346_, 0u, _e5351_)), bitcast<f32>(select(_e5357_, 0u, _e5362_)), bitcast<f32>(select(_e5368_, 0u, _e5373_)), bitcast<f32>(select(_e5379_, 0u, _e5384_)));
                                        }
                                        let _e5391_ = (_e5244_ + 3u);
                                        let _e5393_ = local_46_;
                                        let _e5395_ = bitcast<u32>(_e5393_.x);
                                        let _e5396_ = (_e5395_ & 2139095040u);
                                        if (_e5396_ == 2139095040u) {
                                            phi_8931_ = true;
                                        } else {
                                            phi_8931_ = (_e5396_ == 0u);
                                        }
                                        let _e5400_ = phi_8931_;
                                        let _e5404_ = local_47_;
                                        let _e5406_ = bitcast<u32>(_e5404_.y);
                                        let _e5407_ = (_e5406_ & 2139095040u);
                                        if (_e5407_ == 2139095040u) {
                                            phi_8948_ = true;
                                        } else {
                                            phi_8948_ = (_e5407_ == 0u);
                                        }
                                        let _e5411_ = phi_8948_;
                                        let _e5415_ = local_48_;
                                        let _e5417_ = bitcast<u32>(_e5415_.z);
                                        let _e5418_ = (_e5417_ & 2139095040u);
                                        if (_e5418_ == 2139095040u) {
                                            phi_8965_ = true;
                                        } else {
                                            phi_8965_ = (_e5418_ == 0u);
                                        }
                                        let _e5422_ = phi_8965_;
                                        let _e5426_ = local_49_;
                                        let _e5428_ = bitcast<u32>(_e5426_.w);
                                        let _e5429_ = (_e5428_ & 2139095040u);
                                        if (_e5429_ == 2139095040u) {
                                            phi_8982_ = true;
                                        } else {
                                            phi_8982_ = (_e5429_ == 0u);
                                        }
                                        let _e5433_ = phi_8982_;
                                        let _e5437_ = (_e5391_ < _e90_);
                                        if _e5437_ {
                                            if _e5437_ {
                                            } else {
                                                break;
                                            }
                                            tile_checkpoints.member[_e5391_] = vec4<f32>(bitcast<f32>(select(_e5395_, 0u, _e5400_)), bitcast<f32>(select(_e5406_, 0u, _e5411_)), bitcast<f32>(select(_e5417_, 0u, _e5422_)), bitcast<f32>(select(_e5428_, 0u, _e5433_)));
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
fn strip_lm_fwd_256(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>) {
    wg_id_1_ = wg_id;
    local_id_1_ = local_id;
    function_();
    return;
}
