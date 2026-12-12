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

struct type_20_ {
    member: f32,
    member_1_: f32,
}

struct type_21_ {
    member: f32,
    member_1_: f32,
    member_2_: f32,
}

struct type_22_ {
    member: f32,
    member_1_: f32,
    member_2_: f32,
    member_3_: f32,
    member_4_: f32,
    member_5_: f32,
    member_6_: f32,
}

var<private> wg_id_1_: vec3<u32>;
var<private> local_id_1_: vec3<u32>;
@group(0) @binding(0) 
var<uniform> uniforms: type_14_;
@group(0) @binding(1) 
var<storage> inputs: type_6_;
@group(0) @binding(2) 
var<storage> p_carrier: type_6_;
@group(0) @binding(3) 
var<storage> cell_params: type_6_;
var<workgroup> scan_scratch: array<f32, 512>;
var<workgroup> halo: array<f32, 4>;
@group(0) @binding(4) 
var<storage, read_write> tile_checkpoints: type_6_;
@group(0) @binding(5) 
var<storage, read_write> y_s_outputs: type_6_;
@group(0) @binding(6) 
var<storage, read_write> e_outputs: type_6_;

fn function_() {
    var phi_247_: vec4<f32>;
    var phi_260_: vec4<f32>;
    var phi_273_: vec4<f32>;
    var phi_286_: vec4<f32>;
    var phi_299_: vec4<f32>;
    var phi_312_: vec4<f32>;
    var phi_325_: vec4<f32>;
    var phi_338_: vec4<f32>;
    var phi_351_: vec4<f32>;
    var phi_364_: vec4<f32>;
    var phi_377_: vec4<f32>;
    var phi_390_: vec4<f32>;
    var phi_403_: vec4<f32>;
    var phi_416_: vec4<f32>;
    var phi_429_: vec4<f32>;
    var phi_470_: vec4<f32>;
    var phi_483_: vec4<f32>;
    var phi_496_: vec4<f32>;
    var phi_509_: vec4<f32>;
    var phi_522_: vec4<f32>;
    var phi_535_: vec4<f32>;
    var phi_548_: vec4<f32>;
    var phi_561_: vec4<f32>;
    var phi_574_: vec4<f32>;
    var phi_587_: vec4<f32>;
    var phi_10212_: bool;
    var phi_589_: vec4<f32>;
    var phi_592_: vec4<f32>;
    var phi_594_: vec4<f32>;
    var phi_596_: vec4<f32>;
    var phi_598_: vec4<f32>;
    var phi_600_: vec4<f32>;
    var phi_602_: vec4<f32>;
    var phi_604_: vec4<f32>;
    var phi_606_: vec4<f32>;
    var phi_608_: vec4<f32>;
    var phi_610_: u32;
    var phi_631_: u32;
    var phi_653_: bool;
    var phi_670_: bool;
    var phi_687_: bool;
    var phi_704_: bool;
    var phi_733_: bool;
    var phi_750_: bool;
    var phi_767_: bool;
    var phi_784_: bool;
    var phi_813_: bool;
    var phi_830_: bool;
    var phi_847_: bool;
    var phi_864_: bool;
    var phi_893_: bool;
    var phi_910_: bool;
    var phi_927_: bool;
    var phi_944_: bool;
    var phi_973_: bool;
    var phi_990_: bool;
    var phi_1007_: bool;
    var phi_1024_: bool;
    var phi_1053_: bool;
    var phi_1070_: bool;
    var phi_1087_: bool;
    var phi_1104_: bool;
    var phi_1133_: bool;
    var phi_1150_: bool;
    var phi_1167_: bool;
    var phi_1184_: bool;
    var phi_1213_: bool;
    var phi_1230_: bool;
    var phi_1247_: bool;
    var phi_1264_: bool;
    var phi_1293_: bool;
    var phi_1310_: bool;
    var phi_1327_: bool;
    var phi_1344_: bool;
    var phi_1373_: bool;
    var phi_1390_: bool;
    var phi_1407_: bool;
    var phi_1424_: bool;
    var phi_1458_: vec4<f32>;
    var phi_1459_: vec4<f32>;
    var phi_1478_: vec4<f32>;
    var phi_1479_: vec4<f32>;
    var phi_1480_: vec4<f32>;
    var phi_1503_: vec4<f32>;
    var phi_1504_: vec4<f32>;
    var phi_1506_: vec4<f32>;
    var phi_1507_: bool;
    var phi_1533_: vec4<f32>;
    var phi_1534_: vec4<f32>;
    var phi_1535_: vec4<f32>;
    var phi_1537_: vec4<f32>;
    var phi_1538_: bool;
    var phi_10105_: bool;
    var phi_1544_: vec4<f32>;
    var phi_1547_: vec4<f32>;
    var phi_1549_: vec4<f32>;
    var phi_1551_: vec4<f32>;
    var phi_1553_: vec4<f32>;
    var phi_1555_: vec4<f32>;
    var phi_1557_: vec4<f32>;
    var phi_1559_: vec4<f32>;
    var phi_1561_: vec4<f32>;
    var phi_1563_: vec4<f32>;
    var phi_1565_: vec4<f32>;
    var phi_1567_: vec4<f32>;
    var phi_1569_: vec4<f32>;
    var phi_1571_: vec4<f32>;
    var phi_1573_: u32;
    var phi_1591_: f32;
    var phi_1708_: bool;
    var phi_1714_: f32;
    var phi_1715_: f32;
    var phi_1656_: f32;
    var phi_1657_: f32;
    var phi_1716_: f32;
    var phi_1727_: f32;
    var phi_1845_: bool;
    var phi_1851_: f32;
    var phi_1852_: f32;
    var phi_1793_: f32;
    var phi_1794_: f32;
    var phi_1853_: f32;
    var phi_1864_: f32;
    var phi_1981_: bool;
    var phi_1987_: f32;
    var phi_1988_: f32;
    var phi_1929_: f32;
    var phi_1930_: f32;
    var phi_1989_: f32;
    var phi_2000_: f32;
    var phi_2117_: bool;
    var phi_2123_: f32;
    var phi_2124_: f32;
    var phi_2065_: f32;
    var phi_2066_: f32;
    var phi_2125_: f32;
    var phi_2136_: f32;
    var phi_2253_: bool;
    var phi_2259_: f32;
    var phi_2260_: f32;
    var phi_2201_: f32;
    var phi_2202_: f32;
    var phi_2261_: f32;
    var phi_2272_: f32;
    var phi_2389_: bool;
    var phi_2395_: f32;
    var phi_2396_: f32;
    var phi_2337_: f32;
    var phi_2338_: f32;
    var phi_2397_: f32;
    var phi_2408_: f32;
    var phi_2525_: bool;
    var phi_2531_: f32;
    var phi_2532_: f32;
    var phi_2473_: f32;
    var phi_2474_: f32;
    var phi_2533_: f32;
    var phi_2544_: f32;
    var phi_2661_: bool;
    var phi_2667_: f32;
    var phi_2668_: f32;
    var phi_2609_: f32;
    var phi_2610_: f32;
    var phi_2669_: f32;
    var phi_2680_: f32;
    var phi_2797_: bool;
    var phi_2803_: f32;
    var phi_2804_: f32;
    var phi_2745_: f32;
    var phi_2746_: f32;
    var phi_2805_: f32;
    var phi_2816_: f32;
    var phi_2934_: bool;
    var phi_2940_: f32;
    var phi_2941_: f32;
    var phi_2882_: f32;
    var phi_2883_: f32;
    var phi_2942_: f32;
    var phi_2953_: f32;
    var phi_3071_: bool;
    var phi_3077_: f32;
    var phi_3078_: f32;
    var phi_3019_: f32;
    var phi_3020_: f32;
    var phi_3079_: f32;
    var phi_3090_: f32;
    var phi_3207_: bool;
    var phi_3213_: f32;
    var phi_3214_: f32;
    var phi_3155_: f32;
    var phi_3156_: f32;
    var phi_3215_: f32;
    var phi_3226_: f32;
    var phi_3344_: bool;
    var phi_3350_: f32;
    var phi_3351_: f32;
    var phi_3292_: f32;
    var phi_3293_: f32;
    var phi_3352_: f32;
    var phi_3363_: f32;
    var phi_3480_: bool;
    var phi_3486_: f32;
    var phi_3487_: f32;
    var phi_3428_: f32;
    var phi_3429_: f32;
    var phi_3488_: f32;
    var phi_3499_: f32;
    var phi_3616_: bool;
    var phi_3622_: f32;
    var phi_3623_: f32;
    var phi_3564_: f32;
    var phi_3565_: f32;
    var phi_3624_: f32;
    var phi_3638_: f32;
    var phi_3756_: bool;
    var phi_3762_: f32;
    var phi_3763_: f32;
    var phi_3704_: f32;
    var phi_3705_: f32;
    var phi_3764_: f32;
    var phi_3765_: f32;
    var phi_3782_: f32;
    var phi_3900_: bool;
    var phi_3906_: f32;
    var phi_3907_: f32;
    var phi_3848_: f32;
    var phi_3849_: f32;
    var phi_3908_: f32;
    var phi_3909_: f32;
    var phi_3910_: f32;
    var phi_9647_: bool;
    var phi_9662_: bool;
    var phi_3992_: bool;
    var phi_9677_: bool;
    var phi_9692_: bool;
    var phi_4077_: bool;
    var phi_4095_: f32;
    var phi_4096_: f32;
    var phi_4097_: f32;
    var phi_4098_: f32;
    var phi_4109_: f32;
    var phi_4120_: f32;
    var phi_4131_: f32;
    var phi_4142_: f32;
    var phi_4153_: f32;
    var phi_4164_: f32;
    var phi_4175_: type_20_;
    var phi_4194_: u32;
    var phi_4197_: type_20_;
    var phi_4235_: type_20_;
    var phi_4195_: u32;
    var phi_4198_: type_20_;
    var phi_9997_: bool;
    var local: type_20_;
    var local_1_: type_20_;
    var phi_4269_: bool;
    var phi_4284_: u32;
    var phi_4312_: bool;
    var phi_4318_: f32;
    var phi_4436_: bool;
    var phi_4442_: f32;
    var phi_4443_: f32;
    var phi_4384_: f32;
    var phi_4385_: f32;
    var phi_4444_: f32;
    var phi_4562_: bool;
    var phi_4568_: f32;
    var phi_4569_: f32;
    var phi_4510_: f32;
    var phi_4511_: f32;
    var phi_4570_: f32;
    var phi_4691_: bool;
    var phi_4697_: f32;
    var phi_4698_: f32;
    var phi_4639_: f32;
    var phi_4640_: f32;
    var phi_4699_: f32;
    var phi_4816_: bool;
    var phi_4822_: f32;
    var phi_4823_: f32;
    var phi_4764_: f32;
    var phi_4765_: f32;
    var phi_4824_: f32;
    var phi_4862_: u32;
    var phi_4883_: f32;
    var phi_4884_: f32;
    var phi_4885_: f32;
    var phi_4886_: bool;
    var phi_5015_: bool;
    var phi_5021_: f32;
    var phi_5022_: f32;
    var phi_4963_: f32;
    var phi_4964_: f32;
    var phi_5023_: f32;
    var phi_5177_: bool;
    var phi_5183_: f32;
    var phi_5184_: f32;
    var phi_5125_: f32;
    var phi_5126_: f32;
    var phi_5185_: f32;
    var phi_5186_: f32;
    var phi_5304_: bool;
    var phi_5310_: f32;
    var phi_5311_: f32;
    var phi_5252_: f32;
    var phi_5253_: f32;
    var phi_5312_: f32;
    var phi_5347_: u32;
    var phi_5348_: u32;
    var phi_5483_: bool;
    var phi_5489_: f32;
    var phi_5490_: f32;
    var phi_5431_: f32;
    var phi_5432_: f32;
    var phi_5491_: f32;
    var phi_5635_: bool;
    var phi_5641_: f32;
    var phi_5642_: f32;
    var phi_5583_: f32;
    var phi_5584_: f32;
    var phi_5643_: f32;
    var phi_5660_: f32;
    var phi_5682_: f32;
    var phi_5683_: f32;
    var phi_5700_: f32;
    var phi_5714_: f32;
    var phi_5735_: f32;
    var phi_5736_: f32;
    var phi_5751_: f32;
    var phi_9707_: bool;
    var phi_9722_: bool;
    var phi_9737_: bool;
    var phi_5957_: f32;
    var phi_5958_: f32;
    var phi_9752_: bool;
    var phi_9767_: bool;
    var phi_9782_: bool;
    var phi_9797_: bool;
    var phi_9812_: bool;
    var phi_6153_: f32;
    var phi_9831_: f32;
    var phi_9846_: f32;
    var phi_6170_: bool;
    var phi_6177_: type_21_;
    var phi_6178_: type_21_;
    var phi_6179_: bool;
    var phi_6184_: type_21_;
    var phi_6113_: bool;
    var phi_6185_: type_21_;
    var phi_6186_: type_21_;
    var phi_6187_: bool;
    var phi_6191_: type_21_;
    var phi_6192_: type_21_;
    var phi_6193_: bool;
    var phi_6197_: type_21_;
    var phi_6203_: f32;
    var phi_6216_: bool;
    var phi_6222_: f32;
    var phi_6333_: bool;
    var phi_6339_: f32;
    var phi_6246_: bool;
    var phi_6268_: f32;
    var phi_6282_: f32;
    var phi_6306_: bool;
    var phi_6312_: f32;
    var phi_6341_: type_22_;
    var phi_6359_: vec4<f32>;
    var phi_6370_: vec4<f32>;
    var phi_6381_: vec4<f32>;
    var phi_6392_: vec4<f32>;
    var phi_6403_: vec4<f32>;
    var phi_6414_: vec4<f32>;
    var phi_6425_: vec4<f32>;
    var phi_6439_: f32;
    var phi_6450_: f32;
    var phi_6461_: f32;
    var phi_6472_: f32;
    var phi_6483_: f32;
    var phi_6494_: f32;
    var phi_6505_: type_20_;
    var phi_6524_: u32;
    var phi_6527_: type_20_;
    var phi_6565_: type_20_;
    var phi_6525_: u32;
    var phi_6528_: type_20_;
    var phi_10483_: bool;
    var local_2_: type_20_;
    var local_3_: type_20_;
    var phi_6599_: bool;
    var phi_6614_: u32;
    var phi_6642_: bool;
    var phi_6648_: f32;
    var phi_6766_: bool;
    var phi_6772_: f32;
    var phi_6773_: f32;
    var phi_6714_: f32;
    var phi_6715_: f32;
    var phi_6774_: f32;
    var phi_6892_: bool;
    var phi_6898_: f32;
    var phi_6899_: f32;
    var phi_6840_: f32;
    var phi_6841_: f32;
    var phi_6900_: f32;
    var phi_7021_: bool;
    var phi_7027_: f32;
    var phi_7028_: f32;
    var phi_6969_: f32;
    var phi_6970_: f32;
    var phi_7029_: f32;
    var phi_7146_: bool;
    var phi_7152_: f32;
    var phi_7153_: f32;
    var phi_7094_: f32;
    var phi_7095_: f32;
    var phi_7154_: f32;
    var phi_7192_: u32;
    var phi_7213_: f32;
    var phi_7214_: f32;
    var phi_7215_: f32;
    var phi_7216_: bool;
    var phi_7345_: bool;
    var phi_7351_: f32;
    var phi_7352_: f32;
    var phi_7293_: f32;
    var phi_7294_: f32;
    var phi_7353_: f32;
    var phi_7507_: bool;
    var phi_7513_: f32;
    var phi_7514_: f32;
    var phi_7455_: f32;
    var phi_7456_: f32;
    var phi_7515_: f32;
    var phi_7516_: f32;
    var phi_7634_: bool;
    var phi_7640_: f32;
    var phi_7641_: f32;
    var phi_7582_: f32;
    var phi_7583_: f32;
    var phi_7642_: f32;
    var phi_7677_: u32;
    var phi_7678_: u32;
    var phi_7813_: bool;
    var phi_7819_: f32;
    var phi_7820_: f32;
    var phi_7761_: f32;
    var phi_7762_: f32;
    var phi_7821_: f32;
    var phi_7965_: bool;
    var phi_7971_: f32;
    var phi_7972_: f32;
    var phi_7913_: f32;
    var phi_7914_: f32;
    var phi_7973_: f32;
    var phi_7990_: f32;
    var phi_8012_: f32;
    var phi_8013_: f32;
    var phi_8030_: f32;
    var phi_8044_: f32;
    var phi_8065_: f32;
    var phi_8066_: f32;
    var phi_8081_: f32;
    var phi_9857_: bool;
    var phi_9872_: bool;
    var phi_9887_: bool;
    var phi_8287_: f32;
    var phi_8288_: f32;
    var phi_9902_: bool;
    var phi_9917_: bool;
    var phi_9932_: bool;
    var phi_9947_: bool;
    var phi_9962_: bool;
    var phi_8483_: f32;
    var phi_9981_: f32;
    var phi_9996_: f32;
    var phi_8500_: bool;
    var phi_8507_: type_21_;
    var phi_8508_: type_21_;
    var phi_8509_: bool;
    var phi_8514_: type_21_;
    var phi_8443_: bool;
    var phi_8515_: type_21_;
    var phi_8516_: type_21_;
    var phi_8517_: bool;
    var phi_8521_: type_21_;
    var phi_8522_: type_21_;
    var phi_8523_: bool;
    var phi_8527_: type_21_;
    var phi_8533_: f32;
    var phi_8546_: bool;
    var phi_8552_: f32;
    var phi_8663_: bool;
    var phi_8669_: f32;
    var phi_8576_: bool;
    var phi_8598_: f32;
    var phi_8612_: f32;
    var phi_8636_: bool;
    var phi_8642_: f32;
    var phi_8671_: type_22_;
    var phi_8689_: vec4<f32>;
    var phi_8700_: vec4<f32>;
    var phi_8711_: vec4<f32>;
    var phi_8722_: vec4<f32>;
    var phi_8733_: vec4<f32>;
    var phi_8744_: vec4<f32>;
    var phi_8755_: vec4<f32>;
    var phi_10756_: bool;
    var phi_8756_: vec4<f32>;
    var phi_8757_: vec4<f32>;
    var phi_8758_: vec4<f32>;
    var phi_8759_: vec4<f32>;
    var phi_8760_: vec4<f32>;
    var phi_8761_: vec4<f32>;
    var phi_8762_: vec4<f32>;
    var phi_10755_: bool;
    var phi_1545_: vec4<f32>;
    var phi_1548_: vec4<f32>;
    var phi_1550_: vec4<f32>;
    var phi_1552_: vec4<f32>;
    var phi_1554_: vec4<f32>;
    var phi_1556_: vec4<f32>;
    var phi_1558_: vec4<f32>;
    var phi_1560_: vec4<f32>;
    var phi_1562_: vec4<f32>;
    var phi_1564_: vec4<f32>;
    var phi_1566_: vec4<f32>;
    var phi_1568_: vec4<f32>;
    var phi_1570_: vec4<f32>;
    var phi_1572_: vec4<f32>;
    var phi_1574_: u32;
    var phi_10754_: bool;
    var local_4_: vec4<f32>;
    var local_5_: vec4<f32>;
    var local_6_: vec4<f32>;
    var local_7_: vec4<f32>;
    var phi_11018_: bool;
    var phi_590_: vec4<f32>;
    var phi_593_: vec4<f32>;
    var phi_595_: vec4<f32>;
    var phi_597_: vec4<f32>;
    var phi_599_: vec4<f32>;
    var phi_601_: vec4<f32>;
    var phi_603_: vec4<f32>;
    var phi_605_: vec4<f32>;
    var phi_607_: vec4<f32>;
    var phi_609_: vec4<f32>;
    var phi_611_: u32;
    var phi_11017_: bool;
    var local_8_: vec4<f32>;
    var phi_8830_: bool;
    var local_9_: vec4<f32>;
    var phi_8847_: bool;
    var local_10_: vec4<f32>;
    var phi_8864_: bool;
    var local_11_: vec4<f32>;
    var phi_8881_: bool;
    var local_12_: vec4<f32>;
    var phi_8910_: bool;
    var local_13_: vec4<f32>;
    var phi_8927_: bool;
    var local_14_: vec4<f32>;
    var phi_8944_: bool;
    var local_15_: vec4<f32>;
    var phi_8961_: bool;
    var local_16_: vec4<f32>;
    var phi_8990_: bool;
    var local_17_: vec4<f32>;
    var phi_9007_: bool;
    var local_18_: vec4<f32>;
    var phi_9024_: bool;
    var local_19_: vec4<f32>;
    var phi_9041_: bool;
    var local_20_: vec4<f32>;
    var phi_9070_: bool;
    var local_21_: vec4<f32>;
    var phi_9087_: bool;
    var local_22_: vec4<f32>;
    var phi_9104_: bool;
    var local_23_: vec4<f32>;
    var phi_9121_: bool;
    var local_24_: vec4<f32>;
    var phi_9150_: bool;
    var local_25_: vec4<f32>;
    var phi_9167_: bool;
    var local_26_: vec4<f32>;
    var phi_9184_: bool;
    var local_27_: vec4<f32>;
    var phi_9201_: bool;
    var local_28_: vec4<f32>;
    var phi_9230_: bool;
    var local_29_: vec4<f32>;
    var phi_9247_: bool;
    var local_30_: vec4<f32>;
    var phi_9264_: bool;
    var local_31_: vec4<f32>;
    var phi_9281_: bool;
    var local_32_: vec4<f32>;
    var phi_9310_: bool;
    var local_33_: vec4<f32>;
    var phi_9327_: bool;
    var local_34_: vec4<f32>;
    var phi_9344_: bool;
    var local_35_: vec4<f32>;
    var phi_9361_: bool;
    var local_36_: vec4<f32>;
    var phi_9390_: bool;
    var local_37_: vec4<f32>;
    var phi_9407_: bool;
    var local_38_: vec4<f32>;
    var phi_9424_: bool;
    var local_39_: vec4<f32>;
    var phi_9441_: bool;
    var local_40_: vec4<f32>;
    var phi_9470_: bool;
    var local_41_: vec4<f32>;
    var phi_9487_: bool;
    var local_42_: vec4<f32>;
    var phi_9504_: bool;
    var local_43_: vec4<f32>;
    var phi_9521_: bool;
    var local_44_: vec4<f32>;
    var phi_9550_: bool;
    var local_45_: vec4<f32>;
    var phi_9567_: bool;
    var local_46_: vec4<f32>;
    var phi_9584_: bool;
    var local_47_: vec4<f32>;
    var phi_9601_: bool;
    var local_48_: vec4<f32>;
    var local_49_: vec4<f32>;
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
            let _e118_ = wg_id_1_;
            let _e119_ = local_id_1_;
            let _e121_ = arrayLength((&inputs.member));
            let _e123_ = arrayLength((&p_carrier.member));
            let _e125_ = arrayLength((&cell_params.member));
            let _e127_ = arrayLength((&tile_checkpoints.member));
            let _e129_ = arrayLength((&y_s_outputs.member));
            let _e131_ = arrayLength((&e_outputs.member));
            let _e133_ = (_e119_.x & 255u);
            let _e138_ = uniforms.member.member_2_;
            let _e141_ = uniforms.member.member_3_;
            let _e144_ = uniforms.member.member;
            let _e147_ = uniforms.member.member_1_;
            if (_e118_.y >= _e138_) {
            } else {
                if (_e118_.z >= _e141_) {
                } else {
                    if (_e147_ == 0u) {
                    } else {
                        if (_e144_ == 0u) {
                        } else {
                            let _e153_ = ((_e118_.z * _e138_) + _e118_.y);
                            let _e156_ = uniforms.member.member_6_;
                            let _e158_ = ((_e156_ & 1u) != 0u);
                            let _e160_ = ((_e156_ & 2u) != 0u);
                            let _e162_ = ((_e156_ & 4u) != 0u);
                            let _e164_ = (_e153_ * 16u);
                            let _e165_ = (_e164_ < _e125_);
                            if _e165_ {
                                if _e165_ {
                                } else {
                                    break;
                                }
                                let _e168_ = cell_params.member[_e164_];
                                phi_247_ = _e168_;
                            } else {
                                phi_247_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e170_ = phi_247_;
                            let _e171_ = (_e164_ + 1u);
                            let _e172_ = (_e171_ < _e125_);
                            if _e172_ {
                                if _e172_ {
                                } else {
                                    break;
                                }
                                let _e175_ = cell_params.member[_e171_];
                                phi_260_ = _e175_;
                            } else {
                                phi_260_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e177_ = phi_260_;
                            let _e178_ = (_e164_ + 2u);
                            let _e179_ = (_e178_ < _e125_);
                            if _e179_ {
                                if _e179_ {
                                } else {
                                    break;
                                }
                                let _e182_ = cell_params.member[_e178_];
                                phi_273_ = _e182_;
                            } else {
                                phi_273_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e184_ = phi_273_;
                            let _e185_ = (_e164_ + 3u);
                            let _e186_ = (_e185_ < _e125_);
                            if _e186_ {
                                if _e186_ {
                                } else {
                                    break;
                                }
                                let _e189_ = cell_params.member[_e185_];
                                phi_286_ = _e189_;
                            } else {
                                phi_286_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e191_ = phi_286_;
                            let _e192_ = (_e164_ + 4u);
                            let _e193_ = (_e192_ < _e125_);
                            if _e193_ {
                                if _e193_ {
                                } else {
                                    break;
                                }
                                let _e196_ = cell_params.member[_e192_];
                                phi_299_ = _e196_;
                            } else {
                                phi_299_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e198_ = phi_299_;
                            let _e199_ = (_e164_ + 5u);
                            let _e200_ = (_e199_ < _e125_);
                            if _e200_ {
                                if _e200_ {
                                } else {
                                    break;
                                }
                                let _e203_ = cell_params.member[_e199_];
                                phi_312_ = _e203_;
                            } else {
                                phi_312_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e205_ = phi_312_;
                            let _e206_ = (_e164_ + 6u);
                            let _e207_ = (_e206_ < _e125_);
                            if _e207_ {
                                if _e207_ {
                                } else {
                                    break;
                                }
                                let _e210_ = cell_params.member[_e206_];
                                phi_325_ = _e210_;
                            } else {
                                phi_325_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e212_ = phi_325_;
                            let _e213_ = (_e164_ + 7u);
                            let _e214_ = (_e213_ < _e125_);
                            if _e214_ {
                                if _e214_ {
                                } else {
                                    break;
                                }
                                let _e217_ = cell_params.member[_e213_];
                                phi_338_ = _e217_;
                            } else {
                                phi_338_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e219_ = phi_338_;
                            let _e220_ = (_e164_ + 8u);
                            let _e221_ = (_e220_ < _e125_);
                            if _e221_ {
                                if _e221_ {
                                } else {
                                    break;
                                }
                                let _e224_ = cell_params.member[_e220_];
                                phi_351_ = _e224_;
                            } else {
                                phi_351_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e226_ = phi_351_;
                            let _e227_ = (_e164_ + 9u);
                            let _e228_ = (_e227_ < _e125_);
                            if _e228_ {
                                if _e228_ {
                                } else {
                                    break;
                                }
                                let _e231_ = cell_params.member[_e227_];
                                phi_364_ = _e231_;
                            } else {
                                phi_364_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e233_ = phi_364_;
                            let _e234_ = (_e164_ + 10u);
                            let _e235_ = (_e234_ < _e125_);
                            if _e235_ {
                                if _e235_ {
                                } else {
                                    break;
                                }
                                let _e238_ = cell_params.member[_e234_];
                                phi_377_ = _e238_;
                            } else {
                                phi_377_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e240_ = phi_377_;
                            let _e241_ = (_e164_ + 11u);
                            let _e242_ = (_e241_ < _e125_);
                            if _e242_ {
                                if _e242_ {
                                } else {
                                    break;
                                }
                                let _e245_ = cell_params.member[_e241_];
                                phi_390_ = _e245_;
                            } else {
                                phi_390_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e247_ = phi_390_;
                            let _e248_ = (_e164_ + 12u);
                            let _e249_ = (_e248_ < _e125_);
                            if _e249_ {
                                if _e249_ {
                                } else {
                                    break;
                                }
                                let _e252_ = cell_params.member[_e248_];
                                phi_403_ = _e252_;
                            } else {
                                phi_403_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e254_ = phi_403_;
                            let _e255_ = (_e164_ + 13u);
                            let _e256_ = (_e255_ < _e125_);
                            if _e256_ {
                                if _e256_ {
                                } else {
                                    break;
                                }
                                let _e259_ = cell_params.member[_e255_];
                                phi_416_ = _e259_;
                            } else {
                                phi_416_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e261_ = phi_416_;
                            let _e262_ = (_e164_ + 14u);
                            let _e263_ = (_e262_ < _e125_);
                            if _e263_ {
                                if _e263_ {
                                } else {
                                    break;
                                }
                                let _e266_ = cell_params.member[_e262_];
                                phi_429_ = _e266_;
                            } else {
                                phi_429_ = vec4<f32>(0f, 0f, 0f, 0f);
                            }
                            let _e268_ = phi_429_;
                            let _e271_ = ((_e153_ * (_e147_ + 1u)) * 10u);
                            let _e274_ = uniforms.member.member_5_;
                            let _e276_ = select(_e274_, _e147_, (_e274_ == 0u));
                            let _e279_ = uniforms.member.member_4_;
                            let _e282_ = (_e279_ + (_e118_.x * _e276_));
                            if (_e282_ >= _e147_) {
                            } else {
                                let _e284_ = (_e282_ + _e276_);
                                let _e286_ = select(_e147_, _e284_, (_e284_ < _e147_));
                                let _e288_ = (_e271_ + (_e282_ * 10u));
                                let _e289_ = (_e288_ < _e127_);
                                if _e289_ {
                                    if _e289_ {
                                    } else {
                                        break;
                                    }
                                    let _e292_ = tile_checkpoints.member[_e288_];
                                    phi_470_ = _e292_;
                                } else {
                                    phi_470_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e294_ = phi_470_;
                                let _e295_ = (_e288_ + 1u);
                                let _e296_ = (_e295_ < _e127_);
                                if _e296_ {
                                    if _e296_ {
                                    } else {
                                        break;
                                    }
                                    let _e299_ = tile_checkpoints.member[_e295_];
                                    phi_483_ = _e299_;
                                } else {
                                    phi_483_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e301_ = phi_483_;
                                let _e302_ = (_e288_ + 2u);
                                let _e303_ = (_e302_ < _e127_);
                                if _e303_ {
                                    if _e303_ {
                                    } else {
                                        break;
                                    }
                                    let _e306_ = tile_checkpoints.member[_e302_];
                                    phi_496_ = _e306_;
                                } else {
                                    phi_496_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e308_ = phi_496_;
                                let _e309_ = (_e288_ + 3u);
                                let _e310_ = (_e309_ < _e127_);
                                if _e310_ {
                                    if _e310_ {
                                    } else {
                                        break;
                                    }
                                    let _e313_ = tile_checkpoints.member[_e309_];
                                    phi_509_ = _e313_;
                                } else {
                                    phi_509_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e315_ = phi_509_;
                                let _e316_ = (_e288_ + 4u);
                                let _e317_ = (_e316_ < _e127_);
                                if _e317_ {
                                    if _e317_ {
                                    } else {
                                        break;
                                    }
                                    let _e320_ = tile_checkpoints.member[_e316_];
                                    phi_522_ = _e320_;
                                } else {
                                    phi_522_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e322_ = phi_522_;
                                let _e323_ = (_e288_ + 5u);
                                let _e324_ = (_e323_ < _e127_);
                                if _e324_ {
                                    if _e324_ {
                                    } else {
                                        break;
                                    }
                                    let _e327_ = tile_checkpoints.member[_e323_];
                                    phi_535_ = _e327_;
                                } else {
                                    phi_535_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e329_ = phi_535_;
                                let _e330_ = (_e288_ + 6u);
                                let _e331_ = (_e330_ < _e127_);
                                if _e331_ {
                                    if _e331_ {
                                    } else {
                                        break;
                                    }
                                    let _e334_ = tile_checkpoints.member[_e330_];
                                    phi_548_ = _e334_;
                                } else {
                                    phi_548_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e336_ = phi_548_;
                                let _e337_ = (_e288_ + 7u);
                                let _e338_ = (_e337_ < _e127_);
                                if _e338_ {
                                    if _e338_ {
                                    } else {
                                        break;
                                    }
                                    let _e341_ = tile_checkpoints.member[_e337_];
                                    phi_561_ = _e341_;
                                } else {
                                    phi_561_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e343_ = phi_561_;
                                let _e344_ = (_e288_ + 8u);
                                let _e345_ = (_e344_ < _e127_);
                                if _e345_ {
                                    if _e345_ {
                                    } else {
                                        break;
                                    }
                                    let _e348_ = tile_checkpoints.member[_e344_];
                                    phi_574_ = _e348_;
                                } else {
                                    phi_574_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e350_ = phi_574_;
                                let _e351_ = (_e288_ + 9u);
                                let _e352_ = (_e351_ < _e127_);
                                if _e352_ {
                                    if _e352_ {
                                    } else {
                                        break;
                                    }
                                    let _e355_ = tile_checkpoints.member[_e351_];
                                    phi_587_ = _e355_;
                                } else {
                                    phi_587_ = vec4<f32>(0f, 0f, 0f, 0f);
                                }
                                let _e357_ = phi_587_;
                                phi_10212_ = false;
                                phi_589_ = _e357_;
                                phi_592_ = _e350_;
                                phi_594_ = _e343_;
                                phi_596_ = _e336_;
                                phi_598_ = _e329_;
                                phi_600_ = _e322_;
                                phi_602_ = _e315_;
                                phi_604_ = _e308_;
                                phi_606_ = _e301_;
                                phi_608_ = _e294_;
                                phi_610_ = _e282_;
                                loop {
                                    let _e359_ = phi_10212_;
                                    let _e361_ = phi_589_;
                                    let _e363_ = phi_592_;
                                    let _e365_ = phi_594_;
                                    let _e367_ = phi_596_;
                                    let _e369_ = phi_598_;
                                    let _e371_ = phi_600_;
                                    let _e373_ = phi_602_;
                                    let _e375_ = phi_604_;
                                    let _e377_ = phi_606_;
                                    let _e379_ = phi_608_;
                                    let _e381_ = phi_610_;
                                    local_8_ = _e379_;
                                    local_9_ = _e379_;
                                    local_10_ = _e379_;
                                    local_11_ = _e379_;
                                    local_12_ = _e377_;
                                    local_13_ = _e377_;
                                    local_14_ = _e377_;
                                    local_15_ = _e377_;
                                    local_16_ = _e375_;
                                    local_17_ = _e375_;
                                    local_18_ = _e375_;
                                    local_19_ = _e375_;
                                    local_20_ = _e373_;
                                    local_21_ = _e373_;
                                    local_22_ = _e373_;
                                    local_23_ = _e373_;
                                    local_24_ = _e371_;
                                    local_25_ = _e371_;
                                    local_26_ = _e371_;
                                    local_27_ = _e371_;
                                    local_28_ = _e369_;
                                    local_29_ = _e369_;
                                    local_30_ = _e369_;
                                    local_31_ = _e369_;
                                    local_32_ = _e367_;
                                    local_33_ = _e367_;
                                    local_34_ = _e367_;
                                    local_35_ = _e367_;
                                    local_36_ = _e365_;
                                    local_37_ = _e365_;
                                    local_38_ = _e365_;
                                    local_39_ = _e365_;
                                    local_40_ = _e363_;
                                    local_41_ = _e363_;
                                    local_42_ = _e363_;
                                    local_43_ = _e363_;
                                    local_44_ = _e361_;
                                    local_45_ = _e361_;
                                    local_46_ = _e361_;
                                    local_47_ = _e361_;
                                    let _e382_ = (_e381_ < _e286_);
                                    if _e382_ {
                                        let _e383_ = (_e381_ * 256u);
                                        let _e384_ = (_e383_ + _e133_);
                                        let _e385_ = (_e384_ < _e144_);
                                        if (_e383_ >= _e144_) {
                                            phi_631_ = 0u;
                                        } else {
                                            let _e387_ = (_e144_ - _e383_);
                                            phi_631_ = select(_e387_, 256u, (_e387_ > 256u));
                                        }
                                        let _e391_ = phi_631_;
                                        if (_e381_ > _e282_) {
                                            if (_e133_ == 0u) {
                                                let _e395_ = (_e271_ + (_e381_ * 10u));
                                                let _e397_ = bitcast<u32>(_e379_.x);
                                                let _e398_ = (_e397_ & 2139095040u);
                                                if (_e398_ == 2139095040u) {
                                                    phi_653_ = true;
                                                } else {
                                                    phi_653_ = (_e398_ == 0u);
                                                }
                                                let _e402_ = phi_653_;
                                                let _e406_ = bitcast<u32>(_e379_.y);
                                                let _e407_ = (_e406_ & 2139095040u);
                                                if (_e407_ == 2139095040u) {
                                                    phi_670_ = true;
                                                } else {
                                                    phi_670_ = (_e407_ == 0u);
                                                }
                                                let _e411_ = phi_670_;
                                                let _e415_ = bitcast<u32>(_e379_.z);
                                                let _e416_ = (_e415_ & 2139095040u);
                                                if (_e416_ == 2139095040u) {
                                                    phi_687_ = true;
                                                } else {
                                                    phi_687_ = (_e416_ == 0u);
                                                }
                                                let _e420_ = phi_687_;
                                                let _e424_ = bitcast<u32>(_e379_.w);
                                                let _e425_ = (_e424_ & 2139095040u);
                                                if (_e425_ == 2139095040u) {
                                                    phi_704_ = true;
                                                } else {
                                                    phi_704_ = (_e425_ == 0u);
                                                }
                                                let _e429_ = phi_704_;
                                                let _e433_ = (_e395_ < _e127_);
                                                if _e433_ {
                                                    if _e433_ {
                                                    } else {
                                                        phi_11017_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e395_] = vec4<f32>(bitcast<f32>(select(_e397_, 0u, _e402_)), bitcast<f32>(select(_e406_, 0u, _e411_)), bitcast<f32>(select(_e415_, 0u, _e420_)), bitcast<f32>(select(_e424_, 0u, _e429_)));
                                                }
                                                let _e436_ = (_e395_ + 1u);
                                                let _e438_ = bitcast<u32>(_e377_.x);
                                                let _e439_ = (_e438_ & 2139095040u);
                                                if (_e439_ == 2139095040u) {
                                                    phi_733_ = true;
                                                } else {
                                                    phi_733_ = (_e439_ == 0u);
                                                }
                                                let _e443_ = phi_733_;
                                                let _e447_ = bitcast<u32>(_e377_.y);
                                                let _e448_ = (_e447_ & 2139095040u);
                                                if (_e448_ == 2139095040u) {
                                                    phi_750_ = true;
                                                } else {
                                                    phi_750_ = (_e448_ == 0u);
                                                }
                                                let _e452_ = phi_750_;
                                                let _e456_ = bitcast<u32>(_e377_.z);
                                                let _e457_ = (_e456_ & 2139095040u);
                                                if (_e457_ == 2139095040u) {
                                                    phi_767_ = true;
                                                } else {
                                                    phi_767_ = (_e457_ == 0u);
                                                }
                                                let _e461_ = phi_767_;
                                                let _e465_ = bitcast<u32>(_e377_.w);
                                                let _e466_ = (_e465_ & 2139095040u);
                                                if (_e466_ == 2139095040u) {
                                                    phi_784_ = true;
                                                } else {
                                                    phi_784_ = (_e466_ == 0u);
                                                }
                                                let _e470_ = phi_784_;
                                                let _e474_ = (_e436_ < _e127_);
                                                if _e474_ {
                                                    if _e474_ {
                                                    } else {
                                                        phi_11017_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e436_] = vec4<f32>(bitcast<f32>(select(_e438_, 0u, _e443_)), bitcast<f32>(select(_e447_, 0u, _e452_)), bitcast<f32>(select(_e456_, 0u, _e461_)), bitcast<f32>(select(_e465_, 0u, _e470_)));
                                                }
                                                let _e477_ = (_e395_ + 2u);
                                                let _e479_ = bitcast<u32>(_e375_.x);
                                                let _e480_ = (_e479_ & 2139095040u);
                                                if (_e480_ == 2139095040u) {
                                                    phi_813_ = true;
                                                } else {
                                                    phi_813_ = (_e480_ == 0u);
                                                }
                                                let _e484_ = phi_813_;
                                                let _e488_ = bitcast<u32>(_e375_.y);
                                                let _e489_ = (_e488_ & 2139095040u);
                                                if (_e489_ == 2139095040u) {
                                                    phi_830_ = true;
                                                } else {
                                                    phi_830_ = (_e489_ == 0u);
                                                }
                                                let _e493_ = phi_830_;
                                                let _e497_ = bitcast<u32>(_e375_.z);
                                                let _e498_ = (_e497_ & 2139095040u);
                                                if (_e498_ == 2139095040u) {
                                                    phi_847_ = true;
                                                } else {
                                                    phi_847_ = (_e498_ == 0u);
                                                }
                                                let _e502_ = phi_847_;
                                                let _e506_ = bitcast<u32>(_e375_.w);
                                                let _e507_ = (_e506_ & 2139095040u);
                                                if (_e507_ == 2139095040u) {
                                                    phi_864_ = true;
                                                } else {
                                                    phi_864_ = (_e507_ == 0u);
                                                }
                                                let _e511_ = phi_864_;
                                                let _e515_ = (_e477_ < _e127_);
                                                if _e515_ {
                                                    if _e515_ {
                                                    } else {
                                                        phi_11017_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e477_] = vec4<f32>(bitcast<f32>(select(_e479_, 0u, _e484_)), bitcast<f32>(select(_e488_, 0u, _e493_)), bitcast<f32>(select(_e497_, 0u, _e502_)), bitcast<f32>(select(_e506_, 0u, _e511_)));
                                                }
                                                let _e518_ = (_e395_ + 3u);
                                                let _e520_ = bitcast<u32>(_e373_.x);
                                                let _e521_ = (_e520_ & 2139095040u);
                                                if (_e521_ == 2139095040u) {
                                                    phi_893_ = true;
                                                } else {
                                                    phi_893_ = (_e521_ == 0u);
                                                }
                                                let _e525_ = phi_893_;
                                                let _e529_ = bitcast<u32>(_e373_.y);
                                                let _e530_ = (_e529_ & 2139095040u);
                                                if (_e530_ == 2139095040u) {
                                                    phi_910_ = true;
                                                } else {
                                                    phi_910_ = (_e530_ == 0u);
                                                }
                                                let _e534_ = phi_910_;
                                                let _e538_ = bitcast<u32>(_e373_.z);
                                                let _e539_ = (_e538_ & 2139095040u);
                                                if (_e539_ == 2139095040u) {
                                                    phi_927_ = true;
                                                } else {
                                                    phi_927_ = (_e539_ == 0u);
                                                }
                                                let _e543_ = phi_927_;
                                                let _e547_ = bitcast<u32>(_e373_.w);
                                                let _e548_ = (_e547_ & 2139095040u);
                                                if (_e548_ == 2139095040u) {
                                                    phi_944_ = true;
                                                } else {
                                                    phi_944_ = (_e548_ == 0u);
                                                }
                                                let _e552_ = phi_944_;
                                                let _e556_ = (_e518_ < _e127_);
                                                if _e556_ {
                                                    if _e556_ {
                                                    } else {
                                                        phi_11017_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e518_] = vec4<f32>(bitcast<f32>(select(_e520_, 0u, _e525_)), bitcast<f32>(select(_e529_, 0u, _e534_)), bitcast<f32>(select(_e538_, 0u, _e543_)), bitcast<f32>(select(_e547_, 0u, _e552_)));
                                                }
                                                let _e559_ = (_e395_ + 4u);
                                                let _e561_ = bitcast<u32>(_e371_.x);
                                                let _e562_ = (_e561_ & 2139095040u);
                                                if (_e562_ == 2139095040u) {
                                                    phi_973_ = true;
                                                } else {
                                                    phi_973_ = (_e562_ == 0u);
                                                }
                                                let _e566_ = phi_973_;
                                                let _e570_ = bitcast<u32>(_e371_.y);
                                                let _e571_ = (_e570_ & 2139095040u);
                                                if (_e571_ == 2139095040u) {
                                                    phi_990_ = true;
                                                } else {
                                                    phi_990_ = (_e571_ == 0u);
                                                }
                                                let _e575_ = phi_990_;
                                                let _e579_ = bitcast<u32>(_e371_.z);
                                                let _e580_ = (_e579_ & 2139095040u);
                                                if (_e580_ == 2139095040u) {
                                                    phi_1007_ = true;
                                                } else {
                                                    phi_1007_ = (_e580_ == 0u);
                                                }
                                                let _e584_ = phi_1007_;
                                                let _e588_ = bitcast<u32>(_e371_.w);
                                                let _e589_ = (_e588_ & 2139095040u);
                                                if (_e589_ == 2139095040u) {
                                                    phi_1024_ = true;
                                                } else {
                                                    phi_1024_ = (_e589_ == 0u);
                                                }
                                                let _e593_ = phi_1024_;
                                                let _e597_ = (_e559_ < _e127_);
                                                if _e597_ {
                                                    if _e597_ {
                                                    } else {
                                                        phi_11017_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e559_] = vec4<f32>(bitcast<f32>(select(_e561_, 0u, _e566_)), bitcast<f32>(select(_e570_, 0u, _e575_)), bitcast<f32>(select(_e579_, 0u, _e584_)), bitcast<f32>(select(_e588_, 0u, _e593_)));
                                                }
                                                let _e600_ = (_e395_ + 5u);
                                                let _e602_ = bitcast<u32>(_e369_.x);
                                                let _e603_ = (_e602_ & 2139095040u);
                                                if (_e603_ == 2139095040u) {
                                                    phi_1053_ = true;
                                                } else {
                                                    phi_1053_ = (_e603_ == 0u);
                                                }
                                                let _e607_ = phi_1053_;
                                                let _e611_ = bitcast<u32>(_e369_.y);
                                                let _e612_ = (_e611_ & 2139095040u);
                                                if (_e612_ == 2139095040u) {
                                                    phi_1070_ = true;
                                                } else {
                                                    phi_1070_ = (_e612_ == 0u);
                                                }
                                                let _e616_ = phi_1070_;
                                                let _e620_ = bitcast<u32>(_e369_.z);
                                                let _e621_ = (_e620_ & 2139095040u);
                                                if (_e621_ == 2139095040u) {
                                                    phi_1087_ = true;
                                                } else {
                                                    phi_1087_ = (_e621_ == 0u);
                                                }
                                                let _e625_ = phi_1087_;
                                                let _e629_ = bitcast<u32>(_e369_.w);
                                                let _e630_ = (_e629_ & 2139095040u);
                                                if (_e630_ == 2139095040u) {
                                                    phi_1104_ = true;
                                                } else {
                                                    phi_1104_ = (_e630_ == 0u);
                                                }
                                                let _e634_ = phi_1104_;
                                                let _e638_ = (_e600_ < _e127_);
                                                if _e638_ {
                                                    if _e638_ {
                                                    } else {
                                                        phi_11017_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e600_] = vec4<f32>(bitcast<f32>(select(_e602_, 0u, _e607_)), bitcast<f32>(select(_e611_, 0u, _e616_)), bitcast<f32>(select(_e620_, 0u, _e625_)), bitcast<f32>(select(_e629_, 0u, _e634_)));
                                                }
                                                let _e641_ = (_e395_ + 6u);
                                                let _e643_ = bitcast<u32>(_e367_.x);
                                                let _e644_ = (_e643_ & 2139095040u);
                                                if (_e644_ == 2139095040u) {
                                                    phi_1133_ = true;
                                                } else {
                                                    phi_1133_ = (_e644_ == 0u);
                                                }
                                                let _e648_ = phi_1133_;
                                                let _e652_ = bitcast<u32>(_e367_.y);
                                                let _e653_ = (_e652_ & 2139095040u);
                                                if (_e653_ == 2139095040u) {
                                                    phi_1150_ = true;
                                                } else {
                                                    phi_1150_ = (_e653_ == 0u);
                                                }
                                                let _e657_ = phi_1150_;
                                                let _e661_ = bitcast<u32>(_e367_.z);
                                                let _e662_ = (_e661_ & 2139095040u);
                                                if (_e662_ == 2139095040u) {
                                                    phi_1167_ = true;
                                                } else {
                                                    phi_1167_ = (_e662_ == 0u);
                                                }
                                                let _e666_ = phi_1167_;
                                                let _e670_ = bitcast<u32>(_e367_.w);
                                                let _e671_ = (_e670_ & 2139095040u);
                                                if (_e671_ == 2139095040u) {
                                                    phi_1184_ = true;
                                                } else {
                                                    phi_1184_ = (_e671_ == 0u);
                                                }
                                                let _e675_ = phi_1184_;
                                                let _e679_ = (_e641_ < _e127_);
                                                if _e679_ {
                                                    if _e679_ {
                                                    } else {
                                                        phi_11017_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e641_] = vec4<f32>(bitcast<f32>(select(_e643_, 0u, _e648_)), bitcast<f32>(select(_e652_, 0u, _e657_)), bitcast<f32>(select(_e661_, 0u, _e666_)), bitcast<f32>(select(_e670_, 0u, _e675_)));
                                                }
                                                let _e682_ = (_e395_ + 7u);
                                                let _e684_ = bitcast<u32>(_e365_.x);
                                                let _e685_ = (_e684_ & 2139095040u);
                                                if (_e685_ == 2139095040u) {
                                                    phi_1213_ = true;
                                                } else {
                                                    phi_1213_ = (_e685_ == 0u);
                                                }
                                                let _e689_ = phi_1213_;
                                                let _e693_ = bitcast<u32>(_e365_.y);
                                                let _e694_ = (_e693_ & 2139095040u);
                                                if (_e694_ == 2139095040u) {
                                                    phi_1230_ = true;
                                                } else {
                                                    phi_1230_ = (_e694_ == 0u);
                                                }
                                                let _e698_ = phi_1230_;
                                                let _e702_ = bitcast<u32>(_e365_.z);
                                                let _e703_ = (_e702_ & 2139095040u);
                                                if (_e703_ == 2139095040u) {
                                                    phi_1247_ = true;
                                                } else {
                                                    phi_1247_ = (_e703_ == 0u);
                                                }
                                                let _e707_ = phi_1247_;
                                                let _e711_ = bitcast<u32>(_e365_.w);
                                                let _e712_ = (_e711_ & 2139095040u);
                                                if (_e712_ == 2139095040u) {
                                                    phi_1264_ = true;
                                                } else {
                                                    phi_1264_ = (_e712_ == 0u);
                                                }
                                                let _e716_ = phi_1264_;
                                                let _e720_ = (_e682_ < _e127_);
                                                if _e720_ {
                                                    if _e720_ {
                                                    } else {
                                                        phi_11017_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e682_] = vec4<f32>(bitcast<f32>(select(_e684_, 0u, _e689_)), bitcast<f32>(select(_e693_, 0u, _e698_)), bitcast<f32>(select(_e702_, 0u, _e707_)), bitcast<f32>(select(_e711_, 0u, _e716_)));
                                                }
                                                let _e723_ = (_e395_ + 8u);
                                                let _e725_ = bitcast<u32>(_e363_.x);
                                                let _e726_ = (_e725_ & 2139095040u);
                                                if (_e726_ == 2139095040u) {
                                                    phi_1293_ = true;
                                                } else {
                                                    phi_1293_ = (_e726_ == 0u);
                                                }
                                                let _e730_ = phi_1293_;
                                                let _e734_ = bitcast<u32>(_e363_.y);
                                                let _e735_ = (_e734_ & 2139095040u);
                                                if (_e735_ == 2139095040u) {
                                                    phi_1310_ = true;
                                                } else {
                                                    phi_1310_ = (_e735_ == 0u);
                                                }
                                                let _e739_ = phi_1310_;
                                                let _e743_ = bitcast<u32>(_e363_.z);
                                                let _e744_ = (_e743_ & 2139095040u);
                                                if (_e744_ == 2139095040u) {
                                                    phi_1327_ = true;
                                                } else {
                                                    phi_1327_ = (_e744_ == 0u);
                                                }
                                                let _e748_ = phi_1327_;
                                                let _e752_ = bitcast<u32>(_e363_.w);
                                                let _e753_ = (_e752_ & 2139095040u);
                                                if (_e753_ == 2139095040u) {
                                                    phi_1344_ = true;
                                                } else {
                                                    phi_1344_ = (_e753_ == 0u);
                                                }
                                                let _e757_ = phi_1344_;
                                                let _e761_ = (_e723_ < _e127_);
                                                if _e761_ {
                                                    if _e761_ {
                                                    } else {
                                                        phi_11017_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e723_] = vec4<f32>(bitcast<f32>(select(_e725_, 0u, _e730_)), bitcast<f32>(select(_e734_, 0u, _e739_)), bitcast<f32>(select(_e743_, 0u, _e748_)), bitcast<f32>(select(_e752_, 0u, _e757_)));
                                                }
                                                let _e764_ = (_e395_ + 9u);
                                                let _e766_ = bitcast<u32>(_e361_.x);
                                                let _e767_ = (_e766_ & 2139095040u);
                                                if (_e767_ == 2139095040u) {
                                                    phi_1373_ = true;
                                                } else {
                                                    phi_1373_ = (_e767_ == 0u);
                                                }
                                                let _e771_ = phi_1373_;
                                                let _e775_ = bitcast<u32>(_e361_.y);
                                                let _e776_ = (_e775_ & 2139095040u);
                                                if (_e776_ == 2139095040u) {
                                                    phi_1390_ = true;
                                                } else {
                                                    phi_1390_ = (_e776_ == 0u);
                                                }
                                                let _e780_ = phi_1390_;
                                                let _e784_ = bitcast<u32>(_e361_.z);
                                                let _e785_ = (_e784_ & 2139095040u);
                                                if (_e785_ == 2139095040u) {
                                                    phi_1407_ = true;
                                                } else {
                                                    phi_1407_ = (_e785_ == 0u);
                                                }
                                                let _e789_ = phi_1407_;
                                                let _e793_ = bitcast<u32>(_e361_.w);
                                                let _e794_ = (_e793_ & 2139095040u);
                                                if (_e794_ == 2139095040u) {
                                                    phi_1424_ = true;
                                                } else {
                                                    phi_1424_ = (_e794_ == 0u);
                                                }
                                                let _e798_ = phi_1424_;
                                                let _e802_ = (_e764_ < _e127_);
                                                if _e802_ {
                                                    if _e802_ {
                                                    } else {
                                                        phi_11017_ = true;
                                                        break;
                                                    }
                                                    tile_checkpoints.member[_e764_] = vec4<f32>(bitcast<f32>(select(_e766_, 0u, _e771_)), bitcast<f32>(select(_e775_, 0u, _e780_)), bitcast<f32>(select(_e784_, 0u, _e789_)), bitcast<f32>(select(_e793_, 0u, _e798_)));
                                                }
                                            }
                                        }
                                        workgroupBarrier();
                                        let _e807_ = (((_e153_ * _e144_) + _e384_) * select(2u, 1u, _e158_));
                                        if _e385_ {
                                            let _e808_ = (_e807_ < _e121_);
                                            if _e808_ {
                                                if _e808_ {
                                                } else {
                                                    phi_11017_ = true;
                                                    break;
                                                }
                                                let _e811_ = inputs.member[_e807_];
                                                phi_1458_ = _e811_;
                                            } else {
                                                phi_1458_ = vec4<f32>(0f, 0f, 0f, 0f);
                                            }
                                            let _e813_ = phi_1458_;
                                            phi_1459_ = _e813_;
                                        } else {
                                            phi_1459_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        }
                                        let _e815_ = phi_1459_;
                                        if _e385_ {
                                            if _e158_ {
                                                phi_1479_ = vec4<f32>();
                                            } else {
                                                let _e816_ = (_e807_ + 1u);
                                                let _e817_ = (_e816_ < _e121_);
                                                if _e817_ {
                                                    if _e817_ {
                                                    } else {
                                                        phi_11017_ = true;
                                                        break;
                                                    }
                                                    let _e820_ = inputs.member[_e816_];
                                                    phi_1478_ = _e820_;
                                                } else {
                                                    phi_1478_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e822_ = phi_1478_;
                                                phi_1479_ = _e822_;
                                            }
                                            let _e824_ = phi_1479_;
                                            phi_1480_ = _e824_;
                                        } else {
                                            phi_1480_ = vec4<f32>();
                                        }
                                        let _e826_ = phi_1480_;
                                        let _e827_ = select(true, _e158_, _e385_);
                                        let _e829_ = select(_e826_, vec4<f32>(0f, 0f, 0f, 0f), vec4(_e827_));
                                        if _e385_ {
                                            if _e162_ {
                                                let _e830_ = (_e807_ < _e123_);
                                                if _e830_ {
                                                    if _e830_ {
                                                    } else {
                                                        phi_11017_ = true;
                                                        break;
                                                    }
                                                    let _e833_ = p_carrier.member[_e807_];
                                                    phi_1503_ = _e833_;
                                                } else {
                                                    phi_1503_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                }
                                                let _e835_ = phi_1503_;
                                                phi_1504_ = _e835_;
                                            } else {
                                                phi_1504_ = vec4<f32>();
                                            }
                                            let _e837_ = phi_1504_;
                                            phi_1506_ = _e837_;
                                            phi_1507_ = select(true, false, _e162_);
                                        } else {
                                            phi_1506_ = vec4<f32>();
                                            phi_1507_ = true;
                                        }
                                        let _e840_ = phi_1506_;
                                        let _e842_ = phi_1507_;
                                        let _e844_ = select(_e840_, vec4<f32>(0f, 0f, 0f, 0f), vec4(_e842_));
                                        if _e385_ {
                                            if _e162_ {
                                                if _e158_ {
                                                    phi_1534_ = vec4<f32>();
                                                } else {
                                                    let _e845_ = (_e807_ + 1u);
                                                    let _e846_ = (_e845_ < _e123_);
                                                    if _e846_ {
                                                        if _e846_ {
                                                        } else {
                                                            phi_11017_ = true;
                                                            break;
                                                        }
                                                        let _e849_ = p_carrier.member[_e845_];
                                                        phi_1533_ = _e849_;
                                                    } else {
                                                        phi_1533_ = vec4<f32>(0f, 0f, 0f, 0f);
                                                    }
                                                    let _e851_ = phi_1533_;
                                                    phi_1534_ = _e851_;
                                                }
                                                let _e853_ = phi_1534_;
                                                phi_1535_ = _e853_;
                                            } else {
                                                phi_1535_ = vec4<f32>();
                                            }
                                            let _e855_ = phi_1535_;
                                            phi_1537_ = _e855_;
                                            phi_1538_ = select(true, _e158_, _e162_);
                                        } else {
                                            phi_1537_ = vec4<f32>();
                                            phi_1538_ = true;
                                        }
                                        let _e858_ = phi_1537_;
                                        let _e860_ = phi_1538_;
                                        let _e862_ = select(_e858_, vec4<f32>(0f, 0f, 0f, 0f), vec4(_e860_));
                                        phi_10105_ = _e359_;
                                        phi_1544_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_1547_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_1549_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_1551_ = vec4<f32>(0f, 0f, 0f, 0f);
                                        phi_1553_ = _e361_;
                                        phi_1555_ = _e363_;
                                        phi_1557_ = _e365_;
                                        phi_1559_ = _e367_;
                                        phi_1561_ = _e369_;
                                        phi_1563_ = _e371_;
                                        phi_1565_ = _e373_;
                                        phi_1567_ = _e375_;
                                        phi_1569_ = _e377_;
                                        phi_1571_ = _e379_;
                                        phi_1573_ = 0u;
                                        loop {
                                            let _e864_ = phi_10105_;
                                            let _e866_ = phi_1544_;
                                            let _e868_ = phi_1547_;
                                            let _e870_ = phi_1549_;
                                            let _e872_ = phi_1551_;
                                            let _e874_ = phi_1553_;
                                            let _e876_ = phi_1555_;
                                            let _e878_ = phi_1557_;
                                            let _e880_ = phi_1559_;
                                            let _e882_ = phi_1561_;
                                            let _e884_ = phi_1563_;
                                            let _e886_ = phi_1565_;
                                            let _e888_ = phi_1567_;
                                            let _e890_ = phi_1569_;
                                            let _e892_ = phi_1571_;
                                            let _e894_ = phi_1573_;
                                            local_4_ = _e872_;
                                            local_5_ = _e868_;
                                            local_6_ = _e870_;
                                            local_7_ = _e866_;
                                            local_48_ = _e874_;
                                            local_49_ = _e876_;
                                            local_50_ = _e878_;
                                            local_51_ = _e880_;
                                            local_52_ = _e882_;
                                            local_53_ = _e884_;
                                            local_54_ = _e886_;
                                            local_55_ = _e888_;
                                            local_56_ = _e890_;
                                            local_57_ = _e892_;
                                            let _e895_ = (_e894_ < 4u);
                                            if _e895_ {
                                                let _e896_ = (_e894_ & 3u);
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_1591_ = _e170_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_1591_ = _e170_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_1591_ = _e170_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_1591_ = _e170_.w;
                                                        break;
                                                    }
                                                }
                                                let _e903_ = phi_1591_;
                                                let _e904_ = bitcast<u32>(_e903_);
                                                let _e905_ = (_e904_ & 2139095040u);
                                                let _e906_ = (_e905_ == 2139095040u);
                                                if _e906_ {
                                                    if ((_e904_ & 2147483647u) > 2139095040u) {
                                                        phi_1657_ = 0f;
                                                    } else {
                                                        if ((_e904_ & 2147483648u) == 0u) {
                                                            phi_1656_ = 0.999995f;
                                                        } else {
                                                            phi_1656_ = 0f;
                                                        }
                                                        let _e923_ = phi_1656_;
                                                        phi_1657_ = _e923_;
                                                    }
                                                    let _e925_ = phi_1657_;
                                                    phi_1716_ = _e925_;
                                                } else {
                                                    if (_e903_ < 0f) {
                                                        phi_1715_ = 0f;
                                                    } else {
                                                        if (_e903_ > 0.999995f) {
                                                            phi_1714_ = 0.999995f;
                                                        } else {
                                                            if _e906_ {
                                                                phi_1708_ = true;
                                                            } else {
                                                                phi_1708_ = (_e905_ == 0u);
                                                            }
                                                            let _e911_ = phi_1708_;
                                                            phi_1714_ = bitcast<f32>(select(_e904_, 0u, _e911_));
                                                        }
                                                        let _e915_ = phi_1714_;
                                                        phi_1715_ = _e915_;
                                                    }
                                                    let _e917_ = phi_1715_;
                                                    phi_1716_ = _e917_;
                                                }
                                                let _e927_ = phi_1716_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_1727_ = _e177_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_1727_ = _e177_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_1727_ = _e177_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_1727_ = _e177_.w;
                                                        break;
                                                    }
                                                }
                                                let _e934_ = phi_1727_;
                                                let _e935_ = bitcast<u32>(_e934_);
                                                let _e936_ = (_e935_ & 2139095040u);
                                                let _e937_ = (_e936_ == 2139095040u);
                                                if _e937_ {
                                                    if ((_e935_ & 2147483647u) > 2139095040u) {
                                                        phi_1794_ = 0f;
                                                    } else {
                                                        if ((_e935_ & 2147483648u) == 0u) {
                                                            phi_1793_ = 4f;
                                                        } else {
                                                            phi_1793_ = -4f;
                                                        }
                                                        let _e954_ = phi_1793_;
                                                        phi_1794_ = _e954_;
                                                    }
                                                    let _e956_ = phi_1794_;
                                                    phi_1853_ = _e956_;
                                                } else {
                                                    if (_e934_ < -4f) {
                                                        phi_1852_ = -4f;
                                                    } else {
                                                        if (_e934_ > 4f) {
                                                            phi_1851_ = 4f;
                                                        } else {
                                                            if _e937_ {
                                                                phi_1845_ = true;
                                                            } else {
                                                                phi_1845_ = (_e936_ == 0u);
                                                            }
                                                            let _e942_ = phi_1845_;
                                                            phi_1851_ = bitcast<f32>(select(_e935_, 0u, _e942_));
                                                        }
                                                        let _e946_ = phi_1851_;
                                                        phi_1852_ = _e946_;
                                                    }
                                                    let _e948_ = phi_1852_;
                                                    phi_1853_ = _e948_;
                                                }
                                                let _e958_ = phi_1853_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_1864_ = _e184_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_1864_ = _e184_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_1864_ = _e184_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_1864_ = _e184_.w;
                                                        break;
                                                    }
                                                }
                                                let _e965_ = phi_1864_;
                                                let _e966_ = bitcast<u32>(_e965_);
                                                let _e967_ = (_e966_ & 2139095040u);
                                                let _e968_ = (_e967_ == 2139095040u);
                                                if _e968_ {
                                                    if ((_e966_ & 2147483647u) > 2139095040u) {
                                                        phi_1930_ = 0f;
                                                    } else {
                                                        if ((_e966_ & 2147483648u) == 0u) {
                                                            phi_1929_ = 4f;
                                                        } else {
                                                            phi_1929_ = 0f;
                                                        }
                                                        let _e985_ = phi_1929_;
                                                        phi_1930_ = _e985_;
                                                    }
                                                    let _e987_ = phi_1930_;
                                                    phi_1989_ = _e987_;
                                                } else {
                                                    if (_e965_ < 0f) {
                                                        phi_1988_ = 0f;
                                                    } else {
                                                        if (_e965_ > 4f) {
                                                            phi_1987_ = 4f;
                                                        } else {
                                                            if _e968_ {
                                                                phi_1981_ = true;
                                                            } else {
                                                                phi_1981_ = (_e967_ == 0u);
                                                            }
                                                            let _e973_ = phi_1981_;
                                                            phi_1987_ = bitcast<f32>(select(_e966_, 0u, _e973_));
                                                        }
                                                        let _e977_ = phi_1987_;
                                                        phi_1988_ = _e977_;
                                                    }
                                                    let _e979_ = phi_1988_;
                                                    phi_1989_ = _e979_;
                                                }
                                                let _e989_ = phi_1989_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_2000_ = _e191_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_2000_ = _e191_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_2000_ = _e191_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_2000_ = _e191_.w;
                                                        break;
                                                    }
                                                }
                                                let _e996_ = phi_2000_;
                                                let _e997_ = bitcast<u32>(_e996_);
                                                let _e998_ = (_e997_ & 2139095040u);
                                                let _e999_ = (_e998_ == 2139095040u);
                                                if _e999_ {
                                                    if ((_e997_ & 2147483647u) > 2139095040u) {
                                                        phi_2066_ = 0f;
                                                    } else {
                                                        if ((_e997_ & 2147483648u) == 0u) {
                                                            phi_2065_ = 1f;
                                                        } else {
                                                            phi_2065_ = 0f;
                                                        }
                                                        let _e1016_ = phi_2065_;
                                                        phi_2066_ = _e1016_;
                                                    }
                                                    let _e1018_ = phi_2066_;
                                                    phi_2125_ = _e1018_;
                                                } else {
                                                    if (_e996_ < 0f) {
                                                        phi_2124_ = 0f;
                                                    } else {
                                                        if (_e996_ > 1f) {
                                                            phi_2123_ = 1f;
                                                        } else {
                                                            if _e999_ {
                                                                phi_2117_ = true;
                                                            } else {
                                                                phi_2117_ = (_e998_ == 0u);
                                                            }
                                                            let _e1004_ = phi_2117_;
                                                            phi_2123_ = bitcast<f32>(select(_e997_, 0u, _e1004_));
                                                        }
                                                        let _e1008_ = phi_2123_;
                                                        phi_2124_ = _e1008_;
                                                    }
                                                    let _e1010_ = phi_2124_;
                                                    phi_2125_ = _e1010_;
                                                }
                                                let _e1020_ = phi_2125_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_2136_ = _e198_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_2136_ = _e198_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_2136_ = _e198_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_2136_ = _e198_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1027_ = phi_2136_;
                                                let _e1028_ = bitcast<u32>(_e1027_);
                                                let _e1029_ = (_e1028_ & 2139095040u);
                                                let _e1030_ = (_e1029_ == 2139095040u);
                                                if _e1030_ {
                                                    if ((_e1028_ & 2147483647u) > 2139095040u) {
                                                        phi_2202_ = 0f;
                                                    } else {
                                                        if ((_e1028_ & 2147483648u) == 0u) {
                                                            phi_2201_ = 1000000000f;
                                                        } else {
                                                            phi_2201_ = 0f;
                                                        }
                                                        let _e1047_ = phi_2201_;
                                                        phi_2202_ = _e1047_;
                                                    }
                                                    let _e1049_ = phi_2202_;
                                                    phi_2261_ = _e1049_;
                                                } else {
                                                    if (_e1027_ < 0f) {
                                                        phi_2260_ = 0f;
                                                    } else {
                                                        if (_e1027_ > 1000000000f) {
                                                            phi_2259_ = 1000000000f;
                                                        } else {
                                                            if _e1030_ {
                                                                phi_2253_ = true;
                                                            } else {
                                                                phi_2253_ = (_e1029_ == 0u);
                                                            }
                                                            let _e1035_ = phi_2253_;
                                                            phi_2259_ = bitcast<f32>(select(_e1028_, 0u, _e1035_));
                                                        }
                                                        let _e1039_ = phi_2259_;
                                                        phi_2260_ = _e1039_;
                                                    }
                                                    let _e1041_ = phi_2260_;
                                                    phi_2261_ = _e1041_;
                                                }
                                                let _e1051_ = phi_2261_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_2272_ = _e205_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_2272_ = _e205_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_2272_ = _e205_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_2272_ = _e205_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1058_ = phi_2272_;
                                                let _e1059_ = bitcast<u32>(_e1058_);
                                                let _e1060_ = (_e1059_ & 2139095040u);
                                                let _e1061_ = (_e1060_ == 2139095040u);
                                                if _e1061_ {
                                                    if ((_e1059_ & 2147483647u) > 2139095040u) {
                                                        phi_2338_ = 1f;
                                                    } else {
                                                        if ((_e1059_ & 2147483648u) == 0u) {
                                                            phi_2337_ = 1000000f;
                                                        } else {
                                                            phi_2337_ = 0.000000000001f;
                                                        }
                                                        let _e1078_ = phi_2337_;
                                                        phi_2338_ = _e1078_;
                                                    }
                                                    let _e1080_ = phi_2338_;
                                                    phi_2397_ = _e1080_;
                                                } else {
                                                    if (_e1058_ < 0.000000000001f) {
                                                        phi_2396_ = 0.000000000001f;
                                                    } else {
                                                        if (_e1058_ > 1000000f) {
                                                            phi_2395_ = 1000000f;
                                                        } else {
                                                            if _e1061_ {
                                                                phi_2389_ = true;
                                                            } else {
                                                                phi_2389_ = (_e1060_ == 0u);
                                                            }
                                                            let _e1066_ = phi_2389_;
                                                            phi_2395_ = bitcast<f32>(select(_e1059_, 0u, _e1066_));
                                                        }
                                                        let _e1070_ = phi_2395_;
                                                        phi_2396_ = _e1070_;
                                                    }
                                                    let _e1072_ = phi_2396_;
                                                    phi_2397_ = _e1072_;
                                                }
                                                let _e1082_ = phi_2397_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_2408_ = _e212_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_2408_ = _e212_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_2408_ = _e212_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_2408_ = _e212_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1089_ = phi_2408_;
                                                let _e1090_ = bitcast<u32>(_e1089_);
                                                let _e1091_ = (_e1090_ & 2139095040u);
                                                let _e1092_ = (_e1091_ == 2139095040u);
                                                if _e1092_ {
                                                    if ((_e1090_ & 2147483647u) > 2139095040u) {
                                                        phi_2474_ = 0f;
                                                    } else {
                                                        if ((_e1090_ & 2147483648u) == 0u) {
                                                            phi_2473_ = 40f;
                                                        } else {
                                                            phi_2473_ = -40f;
                                                        }
                                                        let _e1109_ = phi_2473_;
                                                        phi_2474_ = _e1109_;
                                                    }
                                                    let _e1111_ = phi_2474_;
                                                    phi_2533_ = _e1111_;
                                                } else {
                                                    if (_e1089_ < -40f) {
                                                        phi_2532_ = -40f;
                                                    } else {
                                                        if (_e1089_ > 40f) {
                                                            phi_2531_ = 40f;
                                                        } else {
                                                            if _e1092_ {
                                                                phi_2525_ = true;
                                                            } else {
                                                                phi_2525_ = (_e1091_ == 0u);
                                                            }
                                                            let _e1097_ = phi_2525_;
                                                            phi_2531_ = bitcast<f32>(select(_e1090_, 0u, _e1097_));
                                                        }
                                                        let _e1101_ = phi_2531_;
                                                        phi_2532_ = _e1101_;
                                                    }
                                                    let _e1103_ = phi_2532_;
                                                    phi_2533_ = _e1103_;
                                                }
                                                let _e1113_ = phi_2533_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_2544_ = _e219_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_2544_ = _e219_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_2544_ = _e219_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_2544_ = _e219_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1120_ = phi_2544_;
                                                let _e1121_ = bitcast<u32>(_e1120_);
                                                let _e1122_ = (_e1121_ & 2139095040u);
                                                let _e1123_ = (_e1122_ == 2139095040u);
                                                if _e1123_ {
                                                    if ((_e1121_ & 2147483647u) > 2139095040u) {
                                                        phi_2610_ = 0f;
                                                    } else {
                                                        if ((_e1121_ & 2147483648u) == 0u) {
                                                            phi_2609_ = 32f;
                                                        } else {
                                                            phi_2609_ = -32f;
                                                        }
                                                        let _e1140_ = phi_2609_;
                                                        phi_2610_ = _e1140_;
                                                    }
                                                    let _e1142_ = phi_2610_;
                                                    phi_2669_ = _e1142_;
                                                } else {
                                                    if (_e1120_ < -32f) {
                                                        phi_2668_ = -32f;
                                                    } else {
                                                        if (_e1120_ > 32f) {
                                                            phi_2667_ = 32f;
                                                        } else {
                                                            if _e1123_ {
                                                                phi_2661_ = true;
                                                            } else {
                                                                phi_2661_ = (_e1122_ == 0u);
                                                            }
                                                            let _e1128_ = phi_2661_;
                                                            phi_2667_ = bitcast<f32>(select(_e1121_, 0u, _e1128_));
                                                        }
                                                        let _e1132_ = phi_2667_;
                                                        phi_2668_ = _e1132_;
                                                    }
                                                    let _e1134_ = phi_2668_;
                                                    phi_2669_ = _e1134_;
                                                }
                                                let _e1144_ = phi_2669_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_2680_ = _e226_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_2680_ = _e226_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_2680_ = _e226_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_2680_ = _e226_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1151_ = phi_2680_;
                                                let _e1152_ = bitcast<u32>(_e1151_);
                                                let _e1153_ = (_e1152_ & 2139095040u);
                                                let _e1154_ = (_e1153_ == 2139095040u);
                                                if _e1154_ {
                                                    if ((_e1152_ & 2147483647u) > 2139095040u) {
                                                        phi_2746_ = 0f;
                                                    } else {
                                                        if ((_e1152_ & 2147483648u) == 0u) {
                                                            phi_2745_ = 4f;
                                                        } else {
                                                            phi_2745_ = -5f;
                                                        }
                                                        let _e1171_ = phi_2745_;
                                                        phi_2746_ = _e1171_;
                                                    }
                                                    let _e1173_ = phi_2746_;
                                                    phi_2805_ = _e1173_;
                                                } else {
                                                    if (_e1151_ < -5f) {
                                                        phi_2804_ = -5f;
                                                    } else {
                                                        if (_e1151_ > 4f) {
                                                            phi_2803_ = 4f;
                                                        } else {
                                                            if _e1154_ {
                                                                phi_2797_ = true;
                                                            } else {
                                                                phi_2797_ = (_e1153_ == 0u);
                                                            }
                                                            let _e1159_ = phi_2797_;
                                                            phi_2803_ = bitcast<f32>(select(_e1152_, 0u, _e1159_));
                                                        }
                                                        let _e1163_ = phi_2803_;
                                                        phi_2804_ = _e1163_;
                                                    }
                                                    let _e1165_ = phi_2804_;
                                                    phi_2805_ = _e1165_;
                                                }
                                                let _e1175_ = phi_2805_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_2816_ = _e233_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_2816_ = _e233_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_2816_ = _e233_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_2816_ = _e233_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1182_ = phi_2816_;
                                                let _e1183_ = bitcast<u32>(_e1182_);
                                                let _e1184_ = (_e1183_ & 2139095040u);
                                                let _e1185_ = (_e1184_ == 2139095040u);
                                                if _e1185_ {
                                                    if ((_e1183_ & 2147483647u) > 2139095040u) {
                                                        phi_2883_ = 0f;
                                                    } else {
                                                        if ((_e1183_ & 2147483648u) == 0u) {
                                                            phi_2882_ = 4f;
                                                        } else {
                                                            phi_2882_ = -4f;
                                                        }
                                                        let _e1202_ = phi_2882_;
                                                        phi_2883_ = _e1202_;
                                                    }
                                                    let _e1204_ = phi_2883_;
                                                    phi_2942_ = _e1204_;
                                                } else {
                                                    if (_e1182_ < -4f) {
                                                        phi_2941_ = -4f;
                                                    } else {
                                                        if (_e1182_ > 4f) {
                                                            phi_2940_ = 4f;
                                                        } else {
                                                            if _e1185_ {
                                                                phi_2934_ = true;
                                                            } else {
                                                                phi_2934_ = (_e1184_ == 0u);
                                                            }
                                                            let _e1190_ = phi_2934_;
                                                            phi_2940_ = bitcast<f32>(select(_e1183_, 0u, _e1190_));
                                                        }
                                                        let _e1194_ = phi_2940_;
                                                        phi_2941_ = _e1194_;
                                                    }
                                                    let _e1196_ = phi_2941_;
                                                    phi_2942_ = _e1196_;
                                                }
                                                let _e1206_ = phi_2942_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_2953_ = _e240_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_2953_ = _e240_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_2953_ = _e240_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_2953_ = _e240_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1213_ = phi_2953_;
                                                let _e1214_ = bitcast<u32>(_e1213_);
                                                let _e1215_ = (_e1214_ & 2139095040u);
                                                let _e1216_ = (_e1215_ == 2139095040u);
                                                if _e1216_ {
                                                    if ((_e1214_ & 2147483647u) > 2139095040u) {
                                                        phi_3020_ = 0f;
                                                    } else {
                                                        if ((_e1214_ & 2147483648u) == 0u) {
                                                            phi_3019_ = 16f;
                                                        } else {
                                                            phi_3019_ = -16f;
                                                        }
                                                        let _e1233_ = phi_3019_;
                                                        phi_3020_ = _e1233_;
                                                    }
                                                    let _e1235_ = phi_3020_;
                                                    phi_3079_ = _e1235_;
                                                } else {
                                                    if (_e1213_ < -16f) {
                                                        phi_3078_ = -16f;
                                                    } else {
                                                        if (_e1213_ > 16f) {
                                                            phi_3077_ = 16f;
                                                        } else {
                                                            if _e1216_ {
                                                                phi_3071_ = true;
                                                            } else {
                                                                phi_3071_ = (_e1215_ == 0u);
                                                            }
                                                            let _e1221_ = phi_3071_;
                                                            phi_3077_ = bitcast<f32>(select(_e1214_, 0u, _e1221_));
                                                        }
                                                        let _e1225_ = phi_3077_;
                                                        phi_3078_ = _e1225_;
                                                    }
                                                    let _e1227_ = phi_3078_;
                                                    phi_3079_ = _e1227_;
                                                }
                                                let _e1237_ = phi_3079_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_3090_ = _e247_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_3090_ = _e247_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_3090_ = _e247_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_3090_ = _e247_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1244_ = phi_3090_;
                                                let _e1245_ = bitcast<u32>(_e1244_);
                                                let _e1246_ = (_e1245_ & 2139095040u);
                                                let _e1247_ = (_e1246_ == 2139095040u);
                                                if _e1247_ {
                                                    if ((_e1245_ & 2147483647u) > 2139095040u) {
                                                        phi_3156_ = 0f;
                                                    } else {
                                                        if ((_e1245_ & 2147483648u) == 0u) {
                                                            phi_3155_ = 32f;
                                                        } else {
                                                            phi_3155_ = 0f;
                                                        }
                                                        let _e1264_ = phi_3155_;
                                                        phi_3156_ = _e1264_;
                                                    }
                                                    let _e1266_ = phi_3156_;
                                                    phi_3215_ = _e1266_;
                                                } else {
                                                    if (_e1244_ < 0f) {
                                                        phi_3214_ = 0f;
                                                    } else {
                                                        if (_e1244_ > 32f) {
                                                            phi_3213_ = 32f;
                                                        } else {
                                                            if _e1247_ {
                                                                phi_3207_ = true;
                                                            } else {
                                                                phi_3207_ = (_e1246_ == 0u);
                                                            }
                                                            let _e1252_ = phi_3207_;
                                                            phi_3213_ = bitcast<f32>(select(_e1245_, 0u, _e1252_));
                                                        }
                                                        let _e1256_ = phi_3213_;
                                                        phi_3214_ = _e1256_;
                                                    }
                                                    let _e1258_ = phi_3214_;
                                                    phi_3215_ = _e1258_;
                                                }
                                                let _e1268_ = phi_3215_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_3226_ = _e254_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_3226_ = _e254_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_3226_ = _e254_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_3226_ = _e254_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1275_ = phi_3226_;
                                                let _e1276_ = bitcast<u32>(_e1275_);
                                                let _e1277_ = (_e1276_ & 2139095040u);
                                                let _e1278_ = (_e1277_ == 2139095040u);
                                                if _e1278_ {
                                                    if ((_e1276_ & 2147483647u) > 2139095040u) {
                                                        phi_3293_ = 0f;
                                                    } else {
                                                        if ((_e1276_ & 2147483648u) == 0u) {
                                                            phi_3292_ = 1f;
                                                        } else {
                                                            phi_3292_ = -1f;
                                                        }
                                                        let _e1295_ = phi_3292_;
                                                        phi_3293_ = _e1295_;
                                                    }
                                                    let _e1297_ = phi_3293_;
                                                    phi_3352_ = _e1297_;
                                                } else {
                                                    if (_e1275_ < -1f) {
                                                        phi_3351_ = -1f;
                                                    } else {
                                                        if (_e1275_ > 1f) {
                                                            phi_3350_ = 1f;
                                                        } else {
                                                            if _e1278_ {
                                                                phi_3344_ = true;
                                                            } else {
                                                                phi_3344_ = (_e1277_ == 0u);
                                                            }
                                                            let _e1283_ = phi_3344_;
                                                            phi_3350_ = bitcast<f32>(select(_e1276_, 0u, _e1283_));
                                                        }
                                                        let _e1287_ = phi_3350_;
                                                        phi_3351_ = _e1287_;
                                                    }
                                                    let _e1289_ = phi_3351_;
                                                    phi_3352_ = _e1289_;
                                                }
                                                let _e1299_ = phi_3352_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_3363_ = _e261_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_3363_ = _e261_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_3363_ = _e261_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_3363_ = _e261_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1306_ = phi_3363_;
                                                let _e1307_ = bitcast<u32>(_e1306_);
                                                let _e1308_ = (_e1307_ & 2139095040u);
                                                let _e1309_ = (_e1308_ == 2139095040u);
                                                if _e1309_ {
                                                    if ((_e1307_ & 2147483647u) > 2139095040u) {
                                                        phi_3429_ = 0f;
                                                    } else {
                                                        if ((_e1307_ & 2147483648u) == 0u) {
                                                            phi_3428_ = 1f;
                                                        } else {
                                                            phi_3428_ = 0f;
                                                        }
                                                        let _e1326_ = phi_3428_;
                                                        phi_3429_ = _e1326_;
                                                    }
                                                    let _e1328_ = phi_3429_;
                                                    phi_3488_ = _e1328_;
                                                } else {
                                                    if (_e1306_ < 0f) {
                                                        phi_3487_ = 0f;
                                                    } else {
                                                        if (_e1306_ > 1f) {
                                                            phi_3486_ = 1f;
                                                        } else {
                                                            if _e1309_ {
                                                                phi_3480_ = true;
                                                            } else {
                                                                phi_3480_ = (_e1308_ == 0u);
                                                            }
                                                            let _e1314_ = phi_3480_;
                                                            phi_3486_ = bitcast<f32>(select(_e1307_, 0u, _e1314_));
                                                        }
                                                        let _e1318_ = phi_3486_;
                                                        phi_3487_ = _e1318_;
                                                    }
                                                    let _e1320_ = phi_3487_;
                                                    phi_3488_ = _e1320_;
                                                }
                                                let _e1330_ = phi_3488_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_3499_ = _e268_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_3499_ = _e268_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_3499_ = _e268_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_3499_ = _e268_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1337_ = phi_3499_;
                                                let _e1338_ = bitcast<u32>(_e1337_);
                                                let _e1339_ = (_e1338_ & 2139095040u);
                                                let _e1340_ = (_e1339_ == 2139095040u);
                                                if _e1340_ {
                                                    if ((_e1338_ & 2147483647u) > 2139095040u) {
                                                        phi_3565_ = 0f;
                                                    } else {
                                                        if ((_e1338_ & 2147483648u) == 0u) {
                                                            phi_3564_ = 1f;
                                                        } else {
                                                            phi_3564_ = 0f;
                                                        }
                                                        let _e1357_ = phi_3564_;
                                                        phi_3565_ = _e1357_;
                                                    }
                                                    let _e1359_ = phi_3565_;
                                                    phi_3624_ = _e1359_;
                                                } else {
                                                    if (_e1337_ < 0f) {
                                                        phi_3623_ = 0f;
                                                    } else {
                                                        if (_e1337_ > 1f) {
                                                            phi_3622_ = 1f;
                                                        } else {
                                                            if _e1340_ {
                                                                phi_3616_ = true;
                                                            } else {
                                                                phi_3616_ = (_e1339_ == 0u);
                                                            }
                                                            let _e1345_ = phi_3616_;
                                                            phi_3622_ = bitcast<f32>(select(_e1338_, 0u, _e1345_));
                                                        }
                                                        let _e1349_ = phi_3622_;
                                                        phi_3623_ = _e1349_;
                                                    }
                                                    let _e1351_ = phi_3623_;
                                                    phi_3624_ = _e1351_;
                                                }
                                                let _e1361_ = phi_3624_;
                                                if _e385_ {
                                                    switch bitcast<i32>(_e896_) {
                                                        case 0: {
                                                            phi_3638_ = _e815_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_3638_ = _e815_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_3638_ = _e815_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_3638_ = _e815_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e1368_ = phi_3638_;
                                                    let _e1369_ = bitcast<u32>(_e1368_);
                                                    let _e1370_ = (_e1369_ & 2139095040u);
                                                    let _e1371_ = (_e1370_ == 2139095040u);
                                                    if _e1371_ {
                                                        if ((_e1369_ & 2147483647u) > 2139095040u) {
                                                            phi_3705_ = 0f;
                                                        } else {
                                                            if ((_e1369_ & 2147483648u) == 0u) {
                                                                phi_3704_ = 1000000000f;
                                                            } else {
                                                                phi_3704_ = -1000000000f;
                                                            }
                                                            let _e1388_ = phi_3704_;
                                                            phi_3705_ = _e1388_;
                                                        }
                                                        let _e1390_ = phi_3705_;
                                                        phi_3764_ = _e1390_;
                                                    } else {
                                                        if (_e1368_ < -1000000000f) {
                                                            phi_3763_ = -1000000000f;
                                                        } else {
                                                            if (_e1368_ > 1000000000f) {
                                                                phi_3762_ = 1000000000f;
                                                            } else {
                                                                if _e1371_ {
                                                                    phi_3756_ = true;
                                                                } else {
                                                                    phi_3756_ = (_e1370_ == 0u);
                                                                }
                                                                let _e1376_ = phi_3756_;
                                                                phi_3762_ = bitcast<f32>(select(_e1369_, 0u, _e1376_));
                                                            }
                                                            let _e1380_ = phi_3762_;
                                                            phi_3763_ = _e1380_;
                                                        }
                                                        let _e1382_ = phi_3763_;
                                                        phi_3764_ = _e1382_;
                                                    }
                                                    let _e1392_ = phi_3764_;
                                                    phi_3765_ = _e1392_;
                                                } else {
                                                    phi_3765_ = 0f;
                                                }
                                                let _e1394_ = phi_3765_;
                                                if _e385_ {
                                                    if _e158_ {
                                                        phi_3909_ = f32();
                                                    } else {
                                                        switch bitcast<i32>(_e896_) {
                                                            case 0: {
                                                                phi_3782_ = _e829_.x;
                                                                break;
                                                            }
                                                            case 1: {
                                                                phi_3782_ = _e829_.y;
                                                                break;
                                                            }
                                                            case 2: {
                                                                phi_3782_ = _e829_.z;
                                                                break;
                                                            }
                                                            default: {
                                                                phi_3782_ = _e829_.w;
                                                                break;
                                                            }
                                                        }
                                                        let _e1401_ = phi_3782_;
                                                        let _e1402_ = bitcast<u32>(_e1401_);
                                                        let _e1403_ = (_e1402_ & 2139095040u);
                                                        let _e1404_ = (_e1403_ == 2139095040u);
                                                        if _e1404_ {
                                                            if ((_e1402_ & 2147483647u) > 2139095040u) {
                                                                phi_3849_ = 0f;
                                                            } else {
                                                                if ((_e1402_ & 2147483648u) == 0u) {
                                                                    phi_3848_ = 1000000000f;
                                                                } else {
                                                                    phi_3848_ = -1000000000f;
                                                                }
                                                                let _e1421_ = phi_3848_;
                                                                phi_3849_ = _e1421_;
                                                            }
                                                            let _e1423_ = phi_3849_;
                                                            phi_3908_ = _e1423_;
                                                        } else {
                                                            if (_e1401_ < -1000000000f) {
                                                                phi_3907_ = -1000000000f;
                                                            } else {
                                                                if (_e1401_ > 1000000000f) {
                                                                    phi_3906_ = 1000000000f;
                                                                } else {
                                                                    if _e1404_ {
                                                                        phi_3900_ = true;
                                                                    } else {
                                                                        phi_3900_ = (_e1403_ == 0u);
                                                                    }
                                                                    let _e1409_ = phi_3900_;
                                                                    phi_3906_ = bitcast<f32>(select(_e1402_, 0u, _e1409_));
                                                                }
                                                                let _e1413_ = phi_3906_;
                                                                phi_3907_ = _e1413_;
                                                            }
                                                            let _e1415_ = phi_3907_;
                                                            phi_3908_ = _e1415_;
                                                        }
                                                        let _e1425_ = phi_3908_;
                                                        phi_3909_ = _e1425_;
                                                    }
                                                    let _e1427_ = phi_3909_;
                                                    phi_3910_ = _e1427_;
                                                } else {
                                                    phi_3910_ = f32();
                                                }
                                                let _e1429_ = phi_3910_;
                                                let _e1430_ = select(_e1429_, 0f, _e827_);
                                                let _e1435_ = select(0f, _e1394_, (bitcast<f32>((bitcast<u32>(_e1394_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                let _e1436_ = (_e1435_ * 499.99997f);
                                                let _e1438_ = select(_e1436_, 0f, (_e1436_ < 0f));
                                                let _e1440_ = select(_e1438_, 1f, (_e1438_ > 1f));
                                                let _e1446_ = (_e1435_ - 0.002f);
                                                if (_e1446_ != _e1446_) {
                                                    phi_9647_ = true;
                                                } else {
                                                    phi_9647_ = (0f >= _e1446_);
                                                }
                                                let _e1450_ = phi_9647_;
                                                let _e1453_ = -(_e1394_);
                                                let _e1458_ = select(0f, _e1453_, (bitcast<f32>((bitcast<u32>(_e1453_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                let _e1459_ = (_e1458_ * 499.99997f);
                                                let _e1461_ = select(_e1459_, 0f, (_e1459_ < 0f));
                                                let _e1463_ = select(_e1461_, 1f, (_e1461_ > 1f));
                                                let _e1469_ = (_e1458_ - 0.002f);
                                                if (_e1469_ != _e1469_) {
                                                    phi_9662_ = true;
                                                } else {
                                                    phi_9662_ = (0f >= _e1469_);
                                                }
                                                let _e1473_ = phi_9662_;
                                                let _e1477_ = bitcast<u32>((((0.001f * (((_e1440_ * _e1440_) * _e1440_) * (2f - _e1440_))) + select(_e1446_, 0f, _e1450_)) + ((0.001f * (((_e1463_ * _e1463_) * _e1463_) * (2f - _e1463_))) + select(_e1469_, 0f, _e1473_))));
                                                let _e1478_ = (_e1477_ & 2139095040u);
                                                if (_e1478_ == 2139095040u) {
                                                    phi_3992_ = true;
                                                } else {
                                                    phi_3992_ = (_e1478_ == 0u);
                                                }
                                                let _e1482_ = phi_3992_;
                                                let _e1484_ = bitcast<f32>(select(_e1477_, 0u, _e1482_));
                                                if _e158_ {
                                                    phi_4097_ = 0f;
                                                    phi_4098_ = _e1484_;
                                                } else {
                                                    let _e1489_ = select(0f, _e1430_, (bitcast<f32>((bitcast<u32>(_e1430_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                    let _e1490_ = (_e1489_ * 499.99997f);
                                                    let _e1492_ = select(_e1490_, 0f, (_e1490_ < 0f));
                                                    let _e1494_ = select(_e1492_, 1f, (_e1492_ > 1f));
                                                    let _e1500_ = (_e1489_ - 0.002f);
                                                    if (_e1500_ != _e1500_) {
                                                        phi_9677_ = true;
                                                    } else {
                                                        phi_9677_ = (0f >= _e1500_);
                                                    }
                                                    let _e1504_ = phi_9677_;
                                                    let _e1507_ = -(_e1430_);
                                                    let _e1512_ = select(0f, _e1507_, (bitcast<f32>((bitcast<u32>(_e1507_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                    let _e1513_ = (_e1512_ * 499.99997f);
                                                    let _e1515_ = select(_e1513_, 0f, (_e1513_ < 0f));
                                                    let _e1517_ = select(_e1515_, 1f, (_e1515_ > 1f));
                                                    let _e1523_ = (_e1512_ - 0.002f);
                                                    if (_e1523_ != _e1523_) {
                                                        phi_9692_ = true;
                                                    } else {
                                                        phi_9692_ = (0f >= _e1523_);
                                                    }
                                                    let _e1527_ = phi_9692_;
                                                    let _e1531_ = bitcast<u32>((((0.001f * (((_e1494_ * _e1494_) * _e1494_) * (2f - _e1494_))) + select(_e1500_, 0f, _e1504_)) + ((0.001f * (((_e1517_ * _e1517_) * _e1517_) * (2f - _e1517_))) + select(_e1523_, 0f, _e1527_))));
                                                    let _e1532_ = (_e1531_ & 2139095040u);
                                                    if (_e1532_ == 2139095040u) {
                                                        phi_4077_ = true;
                                                    } else {
                                                        phi_4077_ = (_e1532_ == 0u);
                                                    }
                                                    let _e1536_ = phi_4077_;
                                                    let _e1538_ = bitcast<f32>(select(_e1531_, 0u, _e1536_));
                                                    let _e1540_ = (0.5f * (_e1484_ + _e1538_));
                                                    if (_e1020_ >= 1f) {
                                                        phi_4095_ = _e1540_;
                                                        phi_4096_ = _e1540_;
                                                    } else {
                                                        phi_4095_ = (_e1538_ + (_e1020_ * (_e1540_ - _e1538_)));
                                                        phi_4096_ = (_e1484_ + (_e1020_ * (_e1540_ - _e1484_)));
                                                    }
                                                    let _e1549_ = phi_4095_;
                                                    let _e1551_ = phi_4096_;
                                                    phi_4097_ = _e1549_;
                                                    phi_4098_ = _e1551_;
                                                }
                                                let _e1553_ = phi_4097_;
                                                let _e1555_ = phi_4098_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_4109_ = _e844_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_4109_ = _e844_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_4109_ = _e844_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_4109_ = _e844_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1562_ = phi_4109_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_4120_ = _e892_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_4120_ = _e892_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_4120_ = _e892_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_4120_ = _e892_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1569_ = phi_4120_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_4131_ = _e888_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_4131_ = _e888_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_4131_ = _e888_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_4131_ = _e888_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1576_ = phi_4131_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_4142_ = _e884_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_4142_ = _e884_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_4142_ = _e884_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_4142_ = _e884_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1583_ = phi_4142_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_4153_ = _e880_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_4153_ = _e880_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_4153_ = _e880_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_4153_ = _e880_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1590_ = phi_4153_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_4164_ = _e876_.x;
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_4164_ = _e876_.y;
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_4164_ = _e876_.z;
                                                        break;
                                                    }
                                                    default: {
                                                        phi_4164_ = _e876_.w;
                                                        break;
                                                    }
                                                }
                                                let _e1597_ = phi_4164_;
                                                let _e1598_ = (1f - _e927_);
                                                if _e385_ {
                                                    phi_4175_ = type_20_(_e927_, (_e1598_ * ((_e958_ * _e1394_) + (_e989_ * _e1555_))));
                                                } else {
                                                    phi_4175_ = type_20_(1f, 0f);
                                                }
                                                let _e1605_ = phi_4175_;
                                                let _e1608_ = (_e133_ & 255u);
                                                let _e1609_ = (_e1608_ < 512u);
                                                if _e1609_ {
                                                } else {
                                                    phi_10754_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e1608_] = _e1605_.member;
                                                let _e1611_ = (256u + _e1608_);
                                                let _e1612_ = (_e1611_ < 512u);
                                                if _e1612_ {
                                                } else {
                                                    phi_10754_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e1611_] = _e1605_.member_1_;
                                                workgroupBarrier();
                                                phi_4194_ = 1u;
                                                phi_4197_ = _e1605_;
                                                loop {
                                                    let _e1615_ = phi_4194_;
                                                    let _e1617_ = phi_4197_;
                                                    local = _e1617_;
                                                    local_1_ = _e1617_;
                                                    let _e1618_ = (_e1615_ < 256u);
                                                    if _e1618_ {
                                                        if (_e1608_ >= _e1615_) {
                                                            let _e1621_ = ((_e1608_ - _e1615_) & 255u);
                                                            if (_e1621_ < 512u) {
                                                            } else {
                                                                phi_9997_ = true;
                                                                break;
                                                            }
                                                            let _e1624_ = scan_scratch[_e1621_];
                                                            let _e1625_ = (256u + _e1621_);
                                                            if (_e1625_ < 512u) {
                                                            } else {
                                                                phi_9997_ = true;
                                                                break;
                                                            }
                                                            let _e1628_ = scan_scratch[_e1625_];
                                                            phi_4235_ = type_20_((_e1617_.member * _e1624_), ((_e1617_.member * _e1628_) + _e1617_.member_1_));
                                                        } else {
                                                            phi_4235_ = _e1617_;
                                                        }
                                                        let _e1636_ = phi_4235_;
                                                        workgroupBarrier();
                                                        if _e1609_ {
                                                        } else {
                                                            phi_9997_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1608_] = _e1636_.member;
                                                        if _e1612_ {
                                                        } else {
                                                            phi_9997_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e1611_] = _e1636_.member_1_;
                                                        workgroupBarrier();
                                                        phi_4195_ = (_e1615_ << bitcast<u32>(1i));
                                                        phi_4198_ = _e1636_;
                                                    } else {
                                                        phi_4195_ = u32();
                                                        phi_4198_ = type_20_();
                                                    }
                                                    let _e1642_ = phi_4195_;
                                                    let _e1644_ = phi_4198_;
                                                    phi_4194_ = _e1642_;
                                                    phi_4197_ = _e1644_;
                                                    phi_9997_ = _e864_;
                                                    if !(_e1618_) {
                                                        break;
                                                    }
                                                }
                                                let _e1647_ = phi_9997_;
                                                phi_10754_ = _e1647_;
                                                if _e1647_ {
                                                    break;
                                                }
                                                let _e1649_ = local;
                                                let _e1652_ = local_1_;
                                                let _e1656_ = bitcast<u32>(((_e1649_.member * _e1569_) + _e1652_.member_1_));
                                                let _e1657_ = (_e1656_ & 2139095040u);
                                                if (_e1657_ == 2139095040u) {
                                                    phi_4269_ = true;
                                                } else {
                                                    phi_4269_ = (_e1657_ == 0u);
                                                }
                                                let _e1661_ = phi_4269_;
                                                let _e1663_ = bitcast<f32>(select(_e1656_, 0u, _e1661_));
                                                let _e1664_ = (_e391_ > 0u);
                                                if _e1664_ {
                                                    if (_e391_ <= 256u) {
                                                        phi_4284_ = (_e391_ - 1u);
                                                    } else {
                                                        phi_4284_ = 255u;
                                                    }
                                                    let _e1668_ = phi_4284_;
                                                    if (_e1668_ < 512u) {
                                                    } else {
                                                        phi_10754_ = true;
                                                        break;
                                                    }
                                                    let _e1671_ = scan_scratch[_e1668_];
                                                    let _e1672_ = (256u + _e1668_);
                                                    if (_e1672_ < 512u) {
                                                    } else {
                                                        phi_10754_ = true;
                                                        break;
                                                    }
                                                    let _e1675_ = scan_scratch[_e1672_];
                                                    let _e1678_ = bitcast<u32>(((_e1671_ * _e1569_) + _e1675_));
                                                    let _e1679_ = (_e1678_ & 2139095040u);
                                                    if (_e1679_ == 2139095040u) {
                                                        phi_4312_ = true;
                                                    } else {
                                                        phi_4312_ = (_e1679_ == 0u);
                                                    }
                                                    let _e1683_ = phi_4312_;
                                                    phi_4318_ = bitcast<f32>(select(_e1678_, 0u, _e1683_));
                                                } else {
                                                    phi_4318_ = _e1569_;
                                                }
                                                let _e1687_ = phi_4318_;
                                                workgroupBarrier();
                                                let _e1688_ = bitcast<u32>(_e1663_);
                                                let _e1689_ = (_e1688_ & 2139095040u);
                                                let _e1690_ = (_e1689_ == 2139095040u);
                                                if _e1690_ {
                                                    if ((_e1688_ & 2147483647u) > 2139095040u) {
                                                        phi_4385_ = 0f;
                                                    } else {
                                                        if ((_e1688_ & 2147483648u) == 0u) {
                                                            phi_4384_ = 1000000000f;
                                                        } else {
                                                            phi_4384_ = -1000000000f;
                                                        }
                                                        let _e1707_ = phi_4384_;
                                                        phi_4385_ = _e1707_;
                                                    }
                                                    let _e1709_ = phi_4385_;
                                                    phi_4444_ = _e1709_;
                                                } else {
                                                    if (_e1663_ < -1000000000f) {
                                                        phi_4443_ = -1000000000f;
                                                    } else {
                                                        if (_e1663_ > 1000000000f) {
                                                            phi_4442_ = 1000000000f;
                                                        } else {
                                                            if _e1690_ {
                                                                phi_4436_ = true;
                                                            } else {
                                                                phi_4436_ = (_e1689_ == 0u);
                                                            }
                                                            let _e1695_ = phi_4436_;
                                                            phi_4442_ = bitcast<f32>(select(_e1688_, 0u, _e1695_));
                                                        }
                                                        let _e1699_ = phi_4442_;
                                                        phi_4443_ = _e1699_;
                                                    }
                                                    let _e1701_ = phi_4443_;
                                                    phi_4444_ = _e1701_;
                                                }
                                                let _e1711_ = phi_4444_;
                                                let _e1712_ = bitcast<u32>(_e1687_);
                                                let _e1713_ = (_e1712_ & 2139095040u);
                                                let _e1714_ = (_e1713_ == 2139095040u);
                                                if _e1714_ {
                                                    if ((_e1712_ & 2147483647u) > 2139095040u) {
                                                        phi_4511_ = 0f;
                                                    } else {
                                                        if ((_e1712_ & 2147483648u) == 0u) {
                                                            phi_4510_ = 1000000000f;
                                                        } else {
                                                            phi_4510_ = -1000000000f;
                                                        }
                                                        let _e1731_ = phi_4510_;
                                                        phi_4511_ = _e1731_;
                                                    }
                                                    let _e1733_ = phi_4511_;
                                                    phi_4570_ = _e1733_;
                                                } else {
                                                    if (_e1687_ < -1000000000f) {
                                                        phi_4569_ = -1000000000f;
                                                    } else {
                                                        if (_e1687_ > 1000000000f) {
                                                            phi_4568_ = 1000000000f;
                                                        } else {
                                                            if _e1714_ {
                                                                phi_4562_ = true;
                                                            } else {
                                                                phi_4562_ = (_e1713_ == 0u);
                                                            }
                                                            let _e1719_ = phi_4562_;
                                                            phi_4568_ = bitcast<f32>(select(_e1712_, 0u, _e1719_));
                                                        }
                                                        let _e1723_ = phi_4568_;
                                                        phi_4569_ = _e1723_;
                                                    }
                                                    let _e1725_ = phi_4569_;
                                                    phi_4570_ = _e1725_;
                                                }
                                                let _e1735_ = phi_4570_;
                                                if _e385_ {
                                                    let _e1736_ = bitcast<u32>(_e1562_);
                                                    let _e1737_ = (_e1736_ & 2139095040u);
                                                    let _e1738_ = (_e1737_ == 2139095040u);
                                                    if _e1738_ {
                                                        if ((_e1736_ & 2147483647u) > 2139095040u) {
                                                            phi_4640_ = 0f;
                                                        } else {
                                                            if ((_e1736_ & 2147483648u) == 0u) {
                                                                phi_4639_ = 64f;
                                                            } else {
                                                                phi_4639_ = -64f;
                                                            }
                                                            let _e1755_ = phi_4639_;
                                                            phi_4640_ = _e1755_;
                                                        }
                                                        let _e1757_ = phi_4640_;
                                                        phi_4699_ = _e1757_;
                                                    } else {
                                                        if (_e1562_ < -64f) {
                                                            phi_4698_ = -64f;
                                                        } else {
                                                            if (_e1562_ > 64f) {
                                                                phi_4697_ = 64f;
                                                            } else {
                                                                if _e1738_ {
                                                                    phi_4691_ = true;
                                                                } else {
                                                                    phi_4691_ = (_e1737_ == 0u);
                                                                }
                                                                let _e1743_ = phi_4691_;
                                                                phi_4697_ = bitcast<f32>(select(_e1736_, 0u, _e1743_));
                                                            }
                                                            let _e1747_ = phi_4697_;
                                                            phi_4698_ = _e1747_;
                                                        }
                                                        let _e1749_ = phi_4698_;
                                                        phi_4699_ = _e1749_;
                                                    }
                                                    let _e1759_ = phi_4699_;
                                                    let _e1760_ = bitcast<u32>(_e1711_);
                                                    let _e1761_ = (_e1760_ & 2139095040u);
                                                    let _e1762_ = (_e1761_ == 2139095040u);
                                                    if _e1762_ {
                                                        if ((_e1760_ & 2147483647u) > 2139095040u) {
                                                            phi_4765_ = 0f;
                                                        } else {
                                                            if ((_e1760_ & 2147483648u) == 0u) {
                                                                phi_4764_ = 1000000000f;
                                                            } else {
                                                                phi_4764_ = 0f;
                                                            }
                                                            let _e1779_ = phi_4764_;
                                                            phi_4765_ = _e1779_;
                                                        }
                                                        let _e1781_ = phi_4765_;
                                                        phi_4824_ = _e1781_;
                                                    } else {
                                                        if (_e1711_ < 0f) {
                                                            phi_4823_ = 0f;
                                                        } else {
                                                            if (_e1711_ > 1000000000f) {
                                                                phi_4822_ = 1000000000f;
                                                            } else {
                                                                if _e1762_ {
                                                                    phi_4816_ = true;
                                                                } else {
                                                                    phi_4816_ = (_e1761_ == 0u);
                                                                }
                                                                let _e1767_ = phi_4816_;
                                                                phi_4822_ = bitcast<f32>(select(_e1760_, 0u, _e1767_));
                                                            }
                                                            let _e1771_ = phi_4822_;
                                                            phi_4823_ = _e1771_;
                                                        }
                                                        let _e1773_ = phi_4823_;
                                                        phi_4824_ = _e1773_;
                                                    }
                                                    let _e1783_ = phi_4824_;
                                                    let _e1784_ = (_e1783_ - _e1051_);
                                                    let _e1787_ = (select(0f, _e1784_, (_e1784_ > 0f)) + _e1082_);
                                                    let _e1788_ = bitcast<u32>(_e1787_);
                                                    if ((_e1788_ & 2147483647u) > 2139095040u) {
                                                        phi_4885_ = f32();
                                                        phi_4886_ = true;
                                                    } else {
                                                        let _e1791_ = (_e1787_ <= 0f);
                                                        if _e1791_ {
                                                            phi_4884_ = f32();
                                                        } else {
                                                            let _e1792_ = (_e1788_ & 2139095040u);
                                                            if (_e1792_ != 2139095040u) {
                                                                let _e1794_ = (_e1792_ == 0u);
                                                                if _e1794_ {
                                                                    phi_4862_ = bitcast<u32>((_e1787_ * 16777216f));
                                                                } else {
                                                                    phi_4862_ = _e1788_;
                                                                }
                                                                let _e1798_ = phi_4862_;
                                                                let _e1808_ = bitcast<f32>(((_e1798_ & 8388607u) | 1065353216u));
                                                                let _e1809_ = (_e1808_ - 1f);
                                                                phi_4883_ = ((f32(((bitcast<i32>(((_e1798_ >> bitcast<u32>(23u)) & 255u)) - 127i) + select(0i, -24i, _e1794_))) + _e1809_) + ((_e1809_ * (2f - _e1808_)) * (0.4407808f + (_e1809_ * (-0.24266946f + (_e1809_ * 0.08161574f))))));
                                                            } else {
                                                                phi_4883_ = 128f;
                                                            }
                                                            let _e1821_ = phi_4883_;
                                                            phi_4884_ = _e1821_;
                                                        }
                                                        let _e1823_ = phi_4884_;
                                                        phi_4885_ = _e1823_;
                                                        phi_4886_ = _e1791_;
                                                    }
                                                    let _e1825_ = phi_4885_;
                                                    let _e1827_ = phi_4886_;
                                                    let _e1829_ = (select(_e1825_, -126f, _e1827_) - _e1113_);
                                                    let _e1833_ = (_e1175_ - (_e1144_ * select(0f, _e1829_, (_e1829_ > 0f))));
                                                    let _e1834_ = bitcast<u32>(_e1833_);
                                                    let _e1835_ = (_e1834_ & 2139095040u);
                                                    let _e1836_ = (_e1835_ == 2139095040u);
                                                    if _e1836_ {
                                                        if ((_e1834_ & 2147483647u) > 2139095040u) {
                                                            phi_4964_ = 0f;
                                                        } else {
                                                            if ((_e1834_ & 2147483648u) == 0u) {
                                                                phi_4963_ = 4f;
                                                            } else {
                                                                phi_4963_ = -5f;
                                                            }
                                                            let _e1853_ = phi_4963_;
                                                            phi_4964_ = _e1853_;
                                                        }
                                                        let _e1855_ = phi_4964_;
                                                        phi_5023_ = _e1855_;
                                                    } else {
                                                        if (_e1833_ < -5f) {
                                                            phi_5022_ = -5f;
                                                        } else {
                                                            if (_e1833_ > 4f) {
                                                                phi_5021_ = 4f;
                                                            } else {
                                                                if _e1836_ {
                                                                    phi_5015_ = true;
                                                                } else {
                                                                    phi_5015_ = (_e1835_ == 0u);
                                                                }
                                                                let _e1841_ = phi_5015_;
                                                                phi_5021_ = bitcast<f32>(select(_e1834_, 0u, _e1841_));
                                                            }
                                                            let _e1845_ = phi_5021_;
                                                            phi_5022_ = _e1845_;
                                                        }
                                                        let _e1847_ = phi_5022_;
                                                        phi_5023_ = _e1847_;
                                                    }
                                                    let _e1857_ = phi_5023_;
                                                    let _e1859_ = select(-5f, _e1857_, (_e1857_ >= -5f));
                                                    let _e1861_ = select(5f, _e1859_, (_e1859_ <= 5f));
                                                    let _e1863_ = bitcast<u32>((_e1861_ + 12582912f));
                                                    let _e1867_ = (_e1861_ - f32((bitcast<i32>(_e1863_) - 1262485504i)));
                                                    let _e1888_ = ((((bitcast<f32>(((_e1863_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e1867_)) * _e1867_)) * _e1867_)) * _e1867_)) * _e1867_))) * (1f + (_e1206_ * _e1759_))) * _e1394_) + (_e1237_ * _e1711_));
                                                    let _e1889_ = bitcast<u32>(_e1888_);
                                                    let _e1890_ = (_e1889_ & 2139095040u);
                                                    let _e1891_ = (_e1890_ == 2139095040u);
                                                    if _e1891_ {
                                                        if ((_e1889_ & 2147483647u) > 2139095040u) {
                                                            phi_5126_ = 0f;
                                                        } else {
                                                            if ((_e1889_ & 2147483648u) == 0u) {
                                                                phi_5125_ = 1000000000f;
                                                            } else {
                                                                phi_5125_ = -1000000000f;
                                                            }
                                                            let _e1908_ = phi_5125_;
                                                            phi_5126_ = _e1908_;
                                                        }
                                                        let _e1910_ = phi_5126_;
                                                        phi_5185_ = _e1910_;
                                                    } else {
                                                        if (_e1888_ < -1000000000f) {
                                                            phi_5184_ = -1000000000f;
                                                        } else {
                                                            if (_e1888_ > 1000000000f) {
                                                                phi_5183_ = 1000000000f;
                                                            } else {
                                                                if _e1891_ {
                                                                    phi_5177_ = true;
                                                                } else {
                                                                    phi_5177_ = (_e1890_ == 0u);
                                                                }
                                                                let _e1896_ = phi_5177_;
                                                                phi_5183_ = bitcast<f32>(select(_e1889_, 0u, _e1896_));
                                                            }
                                                            let _e1900_ = phi_5183_;
                                                            phi_5184_ = _e1900_;
                                                        }
                                                        let _e1902_ = phi_5184_;
                                                        phi_5185_ = _e1902_;
                                                    }
                                                    let _e1912_ = phi_5185_;
                                                    phi_5186_ = _e1912_;
                                                } else {
                                                    phi_5186_ = 0f;
                                                }
                                                let _e1914_ = phi_5186_;
                                                let _e1915_ = bitcast<u32>(_e1914_);
                                                let _e1916_ = (_e1915_ & 2139095040u);
                                                let _e1917_ = (_e1916_ == 2139095040u);
                                                if _e1917_ {
                                                    if ((_e1915_ & 2147483647u) > 2139095040u) {
                                                        phi_5253_ = 0f;
                                                    } else {
                                                        if ((_e1915_ & 2147483648u) == 0u) {
                                                            phi_5252_ = 1000000f;
                                                        } else {
                                                            phi_5252_ = -1000000f;
                                                        }
                                                        let _e1934_ = phi_5252_;
                                                        phi_5253_ = _e1934_;
                                                    }
                                                    let _e1936_ = phi_5253_;
                                                    phi_5312_ = _e1936_;
                                                } else {
                                                    if (_e1914_ < -1000000f) {
                                                        phi_5311_ = -1000000f;
                                                    } else {
                                                        if (_e1914_ > 1000000f) {
                                                            phi_5310_ = 1000000f;
                                                        } else {
                                                            if _e1917_ {
                                                                phi_5304_ = true;
                                                            } else {
                                                                phi_5304_ = (_e1916_ == 0u);
                                                            }
                                                            let _e1922_ = phi_5304_;
                                                            phi_5310_ = bitcast<f32>(select(_e1915_, 0u, _e1922_));
                                                        }
                                                        let _e1926_ = phi_5310_;
                                                        phi_5311_ = _e1926_;
                                                    }
                                                    let _e1928_ = phi_5311_;
                                                    phi_5312_ = _e1928_;
                                                }
                                                let _e1938_ = phi_5312_;
                                                let _e1939_ = (_e1938_ * _e1268_);
                                                let _e1944_ = select(0f, _e1939_, (bitcast<f32>((bitcast<u32>(_e1939_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                let _e1946_ = select(_e1944_, -4096f, (_e1944_ < -4096f));
                                                let _e1948_ = select(_e1946_, 4096f, (_e1946_ > 4096f));
                                                let _e1949_ = (_e391_ == 0u);
                                                if _e1949_ {
                                                    phi_5348_ = 0u;
                                                } else {
                                                    if (_e391_ <= 256u) {
                                                        phi_5347_ = (_e391_ - 1u);
                                                    } else {
                                                        phi_5347_ = 255u;
                                                    }
                                                    let _e1953_ = phi_5347_;
                                                    phi_5348_ = _e1953_;
                                                }
                                                let _e1955_ = phi_5348_;
                                                let _e1956_ = (_e133_ < 512u);
                                                if _e1956_ {
                                                } else {
                                                    phi_10754_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e133_] = _e1938_;
                                                let _e1958_ = (256u + _e133_);
                                                let _e1959_ = (_e1958_ < 512u);
                                                if _e1959_ {
                                                } else {
                                                    phi_10754_ = true;
                                                    break;
                                                }
                                                scan_scratch[_e1958_] = _e1948_;
                                                let _e1961_ = (_e133_ == 0u);
                                                if _e1961_ {
                                                    let _e1962_ = bitcast<u32>(_e1583_);
                                                    let _e1963_ = (_e1962_ & 2139095040u);
                                                    let _e1964_ = (_e1963_ == 2139095040u);
                                                    if _e1964_ {
                                                        if ((_e1962_ & 2147483647u) > 2139095040u) {
                                                            phi_5432_ = 0f;
                                                        } else {
                                                            if ((_e1962_ & 2147483648u) == 0u) {
                                                                phi_5431_ = 1000000f;
                                                            } else {
                                                                phi_5431_ = -1000000f;
                                                            }
                                                            let _e1981_ = phi_5431_;
                                                            phi_5432_ = _e1981_;
                                                        }
                                                        let _e1983_ = phi_5432_;
                                                        phi_5491_ = _e1983_;
                                                    } else {
                                                        if (_e1583_ < -1000000f) {
                                                            phi_5490_ = -1000000f;
                                                        } else {
                                                            if (_e1583_ > 1000000f) {
                                                                phi_5489_ = 1000000f;
                                                            } else {
                                                                if _e1964_ {
                                                                    phi_5483_ = true;
                                                                } else {
                                                                    phi_5483_ = (_e1963_ == 0u);
                                                                }
                                                                let _e1969_ = phi_5483_;
                                                                phi_5489_ = bitcast<f32>(select(_e1962_, 0u, _e1969_));
                                                            }
                                                            let _e1973_ = phi_5489_;
                                                            phi_5490_ = _e1973_;
                                                        }
                                                        let _e1975_ = phi_5490_;
                                                        phi_5491_ = _e1975_;
                                                    }
                                                    let _e1985_ = phi_5491_;
                                                    halo[0] = _e1985_;
                                                    let _e1991_ = select(0f, _e1576_, (bitcast<f32>((bitcast<u32>(_e1576_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                    let _e1993_ = select(_e1991_, -4096f, (_e1991_ < -4096f));
                                                    halo[1] = select(_e1993_, 4096f, (_e1993_ > 4096f));
                                                    let _e1997_ = bitcast<u32>(_e1597_);
                                                    let _e1998_ = (_e1997_ & 2139095040u);
                                                    let _e1999_ = (_e1998_ == 2139095040u);
                                                    if _e1999_ {
                                                        if ((_e1997_ & 2147483647u) > 2139095040u) {
                                                            phi_5584_ = 0f;
                                                        } else {
                                                            if ((_e1997_ & 2147483648u) == 0u) {
                                                                phi_5583_ = 1000000f;
                                                            } else {
                                                                phi_5583_ = -1000000f;
                                                            }
                                                            let _e2016_ = phi_5583_;
                                                            phi_5584_ = _e2016_;
                                                        }
                                                        let _e2018_ = phi_5584_;
                                                        phi_5643_ = _e2018_;
                                                    } else {
                                                        if (_e1597_ < -1000000f) {
                                                            phi_5642_ = -1000000f;
                                                        } else {
                                                            if (_e1597_ > 1000000f) {
                                                                phi_5641_ = 1000000f;
                                                            } else {
                                                                if _e1999_ {
                                                                    phi_5635_ = true;
                                                                } else {
                                                                    phi_5635_ = (_e1998_ == 0u);
                                                                }
                                                                let _e2004_ = phi_5635_;
                                                                phi_5641_ = bitcast<f32>(select(_e1997_, 0u, _e2004_));
                                                            }
                                                            let _e2008_ = phi_5641_;
                                                            phi_5642_ = _e2008_;
                                                        }
                                                        let _e2010_ = phi_5642_;
                                                        phi_5643_ = _e2010_;
                                                    }
                                                    let _e2020_ = phi_5643_;
                                                    halo[3] = _e2020_;
                                                }
                                                workgroupBarrier();
                                                if _e1961_ {
                                                    let _e2028_ = halo[0];
                                                    phi_5660_ = _e2028_;
                                                } else {
                                                    let _e2023_ = ((_e133_ - 1u) & 255u);
                                                    if (_e2023_ < 512u) {
                                                    } else {
                                                        phi_10754_ = true;
                                                        break;
                                                    }
                                                    let _e2026_ = scan_scratch[_e2023_];
                                                    phi_5660_ = _e2026_;
                                                }
                                                let _e2030_ = phi_5660_;
                                                if _e1961_ {
                                                    let _e2042_ = halo[3];
                                                    phi_5683_ = _e2042_;
                                                } else {
                                                    if (_e133_ == 1u) {
                                                        let _e2038_ = halo[0];
                                                        phi_5682_ = _e2038_;
                                                    } else {
                                                        let _e2033_ = ((_e133_ - 2u) & 255u);
                                                        if (_e2033_ < 512u) {
                                                        } else {
                                                            phi_10754_ = true;
                                                            break;
                                                        }
                                                        let _e2036_ = scan_scratch[_e2033_];
                                                        phi_5682_ = _e2036_;
                                                    }
                                                    let _e2040_ = phi_5682_;
                                                    phi_5683_ = _e2040_;
                                                }
                                                let _e2044_ = phi_5683_;
                                                if _e1961_ {
                                                    let _e2052_ = halo[1];
                                                    phi_5700_ = _e2052_;
                                                } else {
                                                    let _e2047_ = (256u + ((_e133_ - 1u) & 255u));
                                                    if (_e2047_ < 512u) {
                                                    } else {
                                                        phi_10754_ = true;
                                                        break;
                                                    }
                                                    let _e2050_ = scan_scratch[_e2047_];
                                                    phi_5700_ = _e2050_;
                                                }
                                                let _e2054_ = phi_5700_;
                                                if _e1664_ {
                                                    if (_e1955_ < 512u) {
                                                    } else {
                                                        phi_10754_ = true;
                                                        break;
                                                    }
                                                    let _e2059_ = scan_scratch[_e1955_];
                                                    phi_5714_ = _e2059_;
                                                } else {
                                                    let _e2056_ = halo[0];
                                                    phi_5714_ = _e2056_;
                                                }
                                                let _e2061_ = phi_5714_;
                                                let _e2062_ = (_e391_ >= 2u);
                                                if _e2062_ {
                                                    let _e2070_ = (_e1955_ - 1u);
                                                    if (_e2070_ < 512u) {
                                                    } else {
                                                        phi_10754_ = true;
                                                        break;
                                                    }
                                                    let _e2073_ = scan_scratch[_e2070_];
                                                    phi_5736_ = _e2073_;
                                                } else {
                                                    if (_e391_ == 1u) {
                                                        let _e2067_ = halo[0];
                                                        phi_5735_ = _e2067_;
                                                    } else {
                                                        let _e2065_ = halo[3];
                                                        phi_5735_ = _e2065_;
                                                    }
                                                    let _e2069_ = phi_5735_;
                                                    phi_5736_ = _e2069_;
                                                }
                                                let _e2075_ = phi_5736_;
                                                if _e1664_ {
                                                    let _e2078_ = (256u + _e1955_);
                                                    if (_e2078_ < 512u) {
                                                    } else {
                                                        phi_10754_ = true;
                                                        break;
                                                    }
                                                    let _e2081_ = scan_scratch[_e2078_];
                                                    phi_5751_ = _e2081_;
                                                } else {
                                                    let _e2077_ = halo[1];
                                                    phi_5751_ = _e2077_;
                                                }
                                                let _e2083_ = phi_5751_;
                                                workgroupBarrier();
                                                if _e385_ {
                                                    let _e2088_ = select(0f, _e2054_, (bitcast<f32>((bitcast<u32>(_e2054_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                    let _e2090_ = select(_e2088_, -4096f, (_e2088_ < -4096f));
                                                    let _e2092_ = select(_e2090_, 4096f, (_e2090_ > 4096f));
                                                    let _e2097_ = select(0f, _e1948_, (bitcast<f32>((bitcast<u32>(_e1948_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                    let _e2099_ = select(_e2097_, -4096f, (_e2097_ < -4096f));
                                                    let _e2101_ = select(_e2099_, 4096f, (_e2099_ > 4096f));
                                                    let _e2102_ = (_e2101_ * _e2101_);
                                                    let _e2103_ = (_e2092_ * _e2092_);
                                                    let _e2104_ = (1f + _e2102_);
                                                    let _e2105_ = (1f + _e2103_);
                                                    if (_e2104_ != _e2104_) {
                                                        phi_9707_ = true;
                                                    } else {
                                                        phi_9707_ = (0.000000000001f >= _e2104_);
                                                    }
                                                    let _e2109_ = phi_9707_;
                                                    let _e2110_ = select(_e2104_, 0.000000000001f, _e2109_);
                                                    let _e2111_ = (0.5f * _e2110_);
                                                    let _e2116_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e2110_) >> bitcast<u32>(1i))));
                                                    let _e2120_ = (_e2116_ * (1.5f - (_e2111_ * (_e2116_ * _e2116_))));
                                                    let _e2124_ = (_e2120_ * (1.5f - (_e2111_ * (_e2120_ * _e2120_))));
                                                    let _e2128_ = (_e2124_ * (1.5f - (_e2111_ * (_e2124_ * _e2124_))));
                                                    if (_e2105_ != _e2105_) {
                                                        phi_9722_ = true;
                                                    } else {
                                                        phi_9722_ = (0.000000000001f >= _e2105_);
                                                    }
                                                    let _e2132_ = phi_9722_;
                                                    let _e2133_ = select(_e2105_, 0.000000000001f, _e2132_);
                                                    let _e2134_ = (0.5f * _e2133_);
                                                    let _e2139_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e2133_) >> bitcast<u32>(1i))));
                                                    let _e2143_ = (_e2139_ * (1.5f - (_e2134_ * (_e2139_ * _e2139_))));
                                                    let _e2147_ = (_e2143_ * (1.5f - (_e2134_ * (_e2143_ * _e2143_))));
                                                    let _e2151_ = (_e2147_ * (1.5f - (_e2134_ * (_e2147_ * _e2147_))));
                                                    let _e2152_ = (_e2104_ * _e2128_);
                                                    let _e2153_ = (_e2105_ * _e2151_);
                                                    let _e2154_ = (_e2152_ + 1f);
                                                    let _e2157_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2154_)));
                                                    let _e2161_ = (_e2157_ + (_e2157_ * (1f - (_e2154_ * _e2157_))));
                                                    let _e2165_ = (_e2161_ + (_e2161_ * (1f - (_e2154_ * _e2161_))));
                                                    let _e2170_ = (_e2102_ * (_e2165_ + (_e2165_ * (1f - (_e2154_ * _e2165_)))));
                                                    let _e2171_ = (_e2153_ + 1f);
                                                    let _e2174_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2171_)));
                                                    let _e2178_ = (_e2174_ + (_e2174_ * (1f - (_e2171_ * _e2174_))));
                                                    let _e2182_ = (_e2178_ + (_e2178_ * (1f - (_e2171_ * _e2178_))));
                                                    let _e2187_ = (_e2103_ * (_e2182_ + (_e2182_ * (1f - (_e2171_ * _e2182_)))));
                                                    let _e2188_ = (_e2152_ + _e2153_);
                                                    let _e2191_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2188_)));
                                                    let _e2195_ = (_e2191_ + (_e2191_ * (1f - (_e2188_ * _e2191_))));
                                                    let _e2199_ = (_e2195_ + (_e2195_ * (1f - (_e2188_ * _e2195_))));
                                                    let _e2203_ = (_e2199_ + (_e2199_ * (1f - (_e2188_ * _e2199_))));
                                                    let _e2209_ = (((_e2101_ + _e2092_) * _e2203_) * (1f + (0.5f * (_e2128_ * _e2151_))));
                                                    let _e2210_ = (_e2170_ + _e2187_);
                                                    let _e2221_ = ((((((_e2210_ * (2f + _e2210_)) + ((_e2170_ * _e2187_) * (1f + _e2210_))) + (_e2101_ * _e2092_)) * _e2203_) * _e2128_) * _e2151_);
                                                    let _e2224_ = bitcast<f32>((bitcast<u32>(_e2092_) & 2147483647u));
                                                    let _e2227_ = bitcast<f32>((bitcast<u32>(_e2101_) & 2147483647u));
                                                    let _e2228_ = (_e2224_ != _e2224_);
                                                    if _e2228_ {
                                                        phi_9737_ = true;
                                                    } else {
                                                        phi_9737_ = (_e2227_ >= _e2224_);
                                                    }
                                                    let _e2231_ = phi_9737_;
                                                    if (select(_e2224_, _e2227_, _e2231_) <= 0f) {
                                                        phi_5957_ = 0f;
                                                        phi_5958_ = 0f;
                                                    } else {
                                                        let _e2235_ = select(_e2209_, -1f, (_e2209_ < -1f));
                                                        let _e2239_ = select(_e2221_, 0f, (_e2221_ < 0f));
                                                        phi_5957_ = select(_e2239_, 1f, (_e2239_ > 1f));
                                                        phi_5958_ = select(_e2235_, 1f, (_e2235_ > 1f));
                                                    }
                                                    let _e2243_ = phi_5957_;
                                                    let _e2245_ = phi_5958_;
                                                    if (_e1330_ > 0f) {
                                                        if _e2228_ {
                                                            phi_9752_ = true;
                                                        } else {
                                                            phi_9752_ = (_e2227_ >= _e2224_);
                                                        }
                                                        let _e2249_ = phi_9752_;
                                                        let _e2250_ = select(_e2224_, _e2227_, _e2249_);
                                                        if (_e2250_ <= 0f) {
                                                            phi_6191_ = type_21_(0f, 0f, 0f);
                                                            phi_6192_ = type_21_();
                                                            phi_6193_ = true;
                                                        } else {
                                                            let _e2252_ = (_e2092_ != _e2092_);
                                                            if _e2252_ {
                                                                phi_9767_ = true;
                                                            } else {
                                                                phi_9767_ = (_e2101_ <= _e2092_);
                                                            }
                                                            let _e2255_ = phi_9767_;
                                                            let _e2256_ = select(_e2092_, _e2101_, _e2255_);
                                                            if _e2252_ {
                                                                phi_9782_ = true;
                                                            } else {
                                                                phi_9782_ = (_e2101_ >= _e2092_);
                                                            }
                                                            let _e2259_ = phi_9782_;
                                                            let _e2260_ = select(_e2092_, _e2101_, _e2259_);
                                                            let _e2262_ = select(_e2256_, -1f, (_e2256_ < -1f));
                                                            let _e2264_ = select(_e2262_, 1f, (_e2262_ > 1f));
                                                            let _e2266_ = select(_e2260_, -1f, (_e2260_ < -1f));
                                                            let _e2268_ = select(_e2266_, 1f, (_e2266_ > 1f));
                                                            let _e2269_ = (_e2268_ - _e2264_);
                                                            if (_e2269_ != _e2269_) {
                                                                phi_9797_ = true;
                                                            } else {
                                                                phi_9797_ = (0f >= _e2269_);
                                                            }
                                                            let _e2273_ = phi_9797_;
                                                            let _e2274_ = select(_e2269_, 0f, _e2273_);
                                                            let _e2275_ = (_e2268_ + _e2264_);
                                                            let _e2276_ = (0.5f * _e2275_);
                                                            let _e2277_ = (0.5f * _e2269_);
                                                            let _e2278_ = (_e2276_ * _e2276_);
                                                            let _e2279_ = (_e2277_ * _e2277_);
                                                            let _e2281_ = (1f - (_e2278_ + _e2279_));
                                                            let _e2285_ = ((_e2281_ * _e2281_) + ((4f * _e2278_) * _e2279_));
                                                            let _e2286_ = (_e2276_ * _e2281_);
                                                            let _e2287_ = (_e2286_ * _e2285_);
                                                            if (_e2250_ <= 1f) {
                                                                let _e2359_ = (2f * _e2278_);
                                                                let _e2365_ = (((_e2281_ - _e2359_) * _e2285_) + (_e2286_ * ((_e2275_ * 2f) * ((2f * _e2279_) - _e2281_))));
                                                                let _e2373_ = (select(-1f, 1f, (_e2101_ >= _e2092_)) * (_e2276_ * (((_e2269_ * -1f) * _e2285_) + (_e2281_ * ((_e2269_ * 2f) * (_e2359_ - _e2281_))))));
                                                                let _e2378_ = bitcast<u32>(_e2287_);
                                                                let _e2379_ = (_e2378_ & 2139095040u);
                                                                if (_e2379_ == 2139095040u) {
                                                                    phi_6113_ = true;
                                                                } else {
                                                                    phi_6113_ = (_e2379_ == 0u);
                                                                }
                                                                let _e2383_ = phi_6113_;
                                                                phi_6185_ = type_21_(bitcast<f32>(select(_e2378_, 0u, _e2383_)), (0.5f * (_e2365_ - _e2373_)), (0.5f * (_e2365_ + _e2373_)));
                                                                phi_6186_ = type_21_();
                                                                phi_6187_ = true;
                                                            } else {
                                                                let _e2289_ = (_e2260_ - _e2256_);
                                                                if (_e2274_ <= 0f) {
                                                                    phi_6178_ = type_21_();
                                                                    phi_6179_ = true;
                                                                } else {
                                                                    let _e2291_ = (_e2289_ <= 0.000001f);
                                                                    if _e2291_ {
                                                                        phi_6177_ = type_21_();
                                                                    } else {
                                                                        if (_e2289_ != _e2289_) {
                                                                            phi_9812_ = true;
                                                                        } else {
                                                                            phi_9812_ = (0.000001f >= _e2289_);
                                                                        }
                                                                        let _e2295_ = phi_9812_;
                                                                        let _e2296_ = select(_e2289_, 0.000001f, _e2295_);
                                                                        let _e2299_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2296_)));
                                                                        let _e2303_ = (_e2299_ + (_e2299_ * (1f - (_e2296_ * _e2299_))));
                                                                        let _e2307_ = (_e2303_ + (_e2303_ * (1f - (_e2296_ * _e2303_))));
                                                                        let _e2311_ = (_e2307_ + (_e2307_ * (1f - (_e2296_ * _e2307_))));
                                                                        let _e2313_ = (_e2287_ * (_e2274_ * _e2311_));
                                                                        if ((_e2101_ - _e2092_) >= 0f) {
                                                                            phi_6153_ = _e2311_;
                                                                        } else {
                                                                            phi_6153_ = -(_e2311_);
                                                                        }
                                                                        let _e2318_ = phi_6153_;
                                                                        if (_e2227_ >= 1f) {
                                                                            phi_9831_ = 0f;
                                                                        } else {
                                                                            let _e2320_ = (1f - _e2102_);
                                                                            phi_9831_ = (((_e2101_ * _e2320_) * _e2320_) * _e2320_);
                                                                        }
                                                                        let _e2325_ = phi_9831_;
                                                                        if (_e2224_ >= 1f) {
                                                                            phi_9846_ = 0f;
                                                                        } else {
                                                                            let _e2329_ = (1f - _e2103_);
                                                                            phi_9846_ = (((_e2092_ * _e2329_) * _e2329_) * _e2329_);
                                                                        }
                                                                        let _e2334_ = phi_9846_;
                                                                        let _e2337_ = bitcast<u32>(_e2313_);
                                                                        let _e2338_ = (_e2337_ & 2139095040u);
                                                                        if (_e2338_ == 2139095040u) {
                                                                            phi_6170_ = true;
                                                                        } else {
                                                                            phi_6170_ = (_e2338_ == 0u);
                                                                        }
                                                                        let _e2342_ = phi_6170_;
                                                                        phi_6177_ = type_21_(bitcast<f32>(select(_e2337_, 0u, _e2342_)), ((_e2313_ - _e2334_) * _e2318_), ((_e2325_ - _e2313_) * _e2318_));
                                                                    }
                                                                    let _e2347_ = phi_6177_;
                                                                    phi_6178_ = _e2347_;
                                                                    phi_6179_ = _e2291_;
                                                                }
                                                                let _e2349_ = phi_6178_;
                                                                let _e2351_ = phi_6179_;
                                                                if _e2351_ {
                                                                    phi_6184_ = type_21_(0f, 0f, 0f);
                                                                } else {
                                                                    phi_6184_ = type_21_();
                                                                }
                                                                let _e2353_ = phi_6184_;
                                                                phi_6185_ = _e2353_;
                                                                phi_6186_ = _e2349_;
                                                                phi_6187_ = _e2351_;
                                                            }
                                                            let _e2388_ = phi_6185_;
                                                            let _e2390_ = phi_6186_;
                                                            let _e2392_ = phi_6187_;
                                                            phi_6191_ = _e2388_;
                                                            phi_6192_ = _e2390_;
                                                            phi_6193_ = _e2392_;
                                                        }
                                                        let _e2394_ = phi_6191_;
                                                        let _e2396_ = phi_6192_;
                                                        let _e2398_ = phi_6193_;
                                                        if _e2398_ {
                                                            phi_6197_ = _e2394_;
                                                        } else {
                                                            phi_6197_ = _e2396_;
                                                        }
                                                        let _e2400_ = phi_6197_;
                                                        phi_6203_ = (((1f - _e1330_) * _e2245_) + (_e1330_ * _e2400_.member));
                                                    } else {
                                                        phi_6203_ = _e2245_;
                                                    }
                                                    let _e2407_ = phi_6203_;
                                                    let _e2410_ = bitcast<u32>((_e2407_ + (_e1299_ * _e2243_)));
                                                    let _e2411_ = (_e2410_ & 2139095040u);
                                                    if (_e2411_ == 2139095040u) {
                                                        phi_6216_ = true;
                                                    } else {
                                                        phi_6216_ = (_e2411_ == 0u);
                                                    }
                                                    let _e2415_ = phi_6216_;
                                                    phi_6222_ = bitcast<f32>(select(_e2410_, 0u, _e2415_));
                                                } else {
                                                    phi_6222_ = 0f;
                                                }
                                                let _e2419_ = phi_6222_;
                                                if _e160_ {
                                                    if _e1956_ {
                                                    } else {
                                                        phi_10754_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e133_] = _e2419_;
                                                    if _e1961_ {
                                                        let _e2437_ = bitcast<u32>(_e1590_);
                                                        let _e2438_ = (_e2437_ & 2139095040u);
                                                        if (_e2438_ == 2139095040u) {
                                                            phi_6246_ = true;
                                                        } else {
                                                            phi_6246_ = (_e2438_ == 0u);
                                                        }
                                                        let _e2442_ = phi_6246_;
                                                        halo[2] = bitcast<f32>(select(_e2437_, 0u, _e2442_));
                                                    }
                                                    workgroupBarrier();
                                                    if _e1961_ {
                                                        let _e2452_ = halo[2];
                                                        phi_6268_ = _e2452_;
                                                    } else {
                                                        let _e2447_ = ((_e133_ - 1u) & 255u);
                                                        if (_e2447_ < 512u) {
                                                        } else {
                                                            phi_10754_ = true;
                                                            break;
                                                        }
                                                        let _e2450_ = scan_scratch[_e2447_];
                                                        phi_6268_ = _e2450_;
                                                    }
                                                    let _e2454_ = phi_6268_;
                                                    if _e1664_ {
                                                        if (_e1955_ < 512u) {
                                                        } else {
                                                            phi_10754_ = true;
                                                            break;
                                                        }
                                                        let _e2459_ = scan_scratch[_e1955_];
                                                        phi_6282_ = _e2459_;
                                                    } else {
                                                        let _e2456_ = halo[2];
                                                        phi_6282_ = _e2456_;
                                                    }
                                                    let _e2461_ = phi_6282_;
                                                    workgroupBarrier();
                                                    if _e385_ {
                                                        let _e2472_ = bitcast<u32>((((1f - _e1361_) * (0.5f * (_e2419_ + _e2454_))) + (_e1361_ * (0.25f * ((_e1938_ + _e2044_) + (_e2030_ + _e2030_))))));
                                                        let _e2473_ = (_e2472_ & 2139095040u);
                                                        if (_e2473_ == 2139095040u) {
                                                            phi_6306_ = true;
                                                        } else {
                                                            phi_6306_ = (_e2473_ == 0u);
                                                        }
                                                        let _e2477_ = phi_6306_;
                                                        phi_6312_ = bitcast<f32>(select(_e2472_, 0u, _e2477_));
                                                    } else {
                                                        phi_6312_ = 0f;
                                                    }
                                                    let _e2481_ = phi_6312_;
                                                    phi_6341_ = type_22_(_e2481_, _e1711_, _e1735_, _e2083_, _e2061_, _e2461_, _e2075_);
                                                } else {
                                                    if _e385_ {
                                                        let _e2426_ = bitcast<u32>((((1f - _e1361_) * _e2419_) + (_e1361_ * (0.5f * (_e1938_ + _e2030_)))));
                                                        let _e2427_ = (_e2426_ & 2139095040u);
                                                        if (_e2427_ == 2139095040u) {
                                                            phi_6333_ = true;
                                                        } else {
                                                            phi_6333_ = (_e2427_ == 0u);
                                                        }
                                                        let _e2431_ = phi_6333_;
                                                        phi_6339_ = bitcast<f32>(select(_e2426_, 0u, _e2431_));
                                                    } else {
                                                        phi_6339_ = 0f;
                                                    }
                                                    let _e2435_ = phi_6339_;
                                                    phi_6341_ = type_22_(_e2435_, _e1711_, _e1735_, _e2083_, _e2061_, 0f, _e2075_);
                                                }
                                                let _e2484_ = phi_6341_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_6359_ = vec4<f32>(_e2484_.member, _e872_.y, _e872_.z, _e872_.w);
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_6359_ = vec4<f32>(_e872_.x, _e2484_.member, _e872_.z, _e872_.w);
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_6359_ = vec4<f32>(_e872_.x, _e872_.y, _e2484_.member, _e872_.w);
                                                        break;
                                                    }
                                                    default: {
                                                        phi_6359_ = vec4<f32>(_e872_.x, _e872_.y, _e872_.z, _e2484_.member);
                                                        break;
                                                    }
                                                }
                                                let _e2514_ = phi_6359_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_6370_ = vec4<f32>(_e2484_.member_1_, _e868_.y, _e868_.z, _e868_.w);
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_6370_ = vec4<f32>(_e868_.x, _e2484_.member_1_, _e868_.z, _e868_.w);
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_6370_ = vec4<f32>(_e868_.x, _e868_.y, _e2484_.member_1_, _e868_.w);
                                                        break;
                                                    }
                                                    default: {
                                                        phi_6370_ = vec4<f32>(_e868_.x, _e868_.y, _e868_.z, _e2484_.member_1_);
                                                        break;
                                                    }
                                                }
                                                let _e2537_ = phi_6370_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_6381_ = vec4<f32>(_e2484_.member_2_, _e892_.y, _e892_.z, _e892_.w);
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_6381_ = vec4<f32>(_e892_.x, _e2484_.member_2_, _e892_.z, _e892_.w);
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_6381_ = vec4<f32>(_e892_.x, _e892_.y, _e2484_.member_2_, _e892_.w);
                                                        break;
                                                    }
                                                    default: {
                                                        phi_6381_ = vec4<f32>(_e892_.x, _e892_.y, _e892_.z, _e2484_.member_2_);
                                                        break;
                                                    }
                                                }
                                                let _e2560_ = phi_6381_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_6392_ = vec4<f32>(_e2484_.member_3_, _e888_.y, _e888_.z, _e888_.w);
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_6392_ = vec4<f32>(_e888_.x, _e2484_.member_3_, _e888_.z, _e888_.w);
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_6392_ = vec4<f32>(_e888_.x, _e888_.y, _e2484_.member_3_, _e888_.w);
                                                        break;
                                                    }
                                                    default: {
                                                        phi_6392_ = vec4<f32>(_e888_.x, _e888_.y, _e888_.z, _e2484_.member_3_);
                                                        break;
                                                    }
                                                }
                                                let _e2583_ = phi_6392_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_6403_ = vec4<f32>(_e2484_.member_4_, _e884_.y, _e884_.z, _e884_.w);
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_6403_ = vec4<f32>(_e884_.x, _e2484_.member_4_, _e884_.z, _e884_.w);
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_6403_ = vec4<f32>(_e884_.x, _e884_.y, _e2484_.member_4_, _e884_.w);
                                                        break;
                                                    }
                                                    default: {
                                                        phi_6403_ = vec4<f32>(_e884_.x, _e884_.y, _e884_.z, _e2484_.member_4_);
                                                        break;
                                                    }
                                                }
                                                let _e2606_ = phi_6403_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_6414_ = vec4<f32>(_e2484_.member_5_, _e880_.y, _e880_.z, _e880_.w);
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_6414_ = vec4<f32>(_e880_.x, _e2484_.member_5_, _e880_.z, _e880_.w);
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_6414_ = vec4<f32>(_e880_.x, _e880_.y, _e2484_.member_5_, _e880_.w);
                                                        break;
                                                    }
                                                    default: {
                                                        phi_6414_ = vec4<f32>(_e880_.x, _e880_.y, _e880_.z, _e2484_.member_5_);
                                                        break;
                                                    }
                                                }
                                                let _e2629_ = phi_6414_;
                                                switch bitcast<i32>(_e896_) {
                                                    case 0: {
                                                        phi_6425_ = vec4<f32>(_e2484_.member_6_, _e876_.y, _e876_.z, _e876_.w);
                                                        break;
                                                    }
                                                    case 1: {
                                                        phi_6425_ = vec4<f32>(_e876_.x, _e2484_.member_6_, _e876_.z, _e876_.w);
                                                        break;
                                                    }
                                                    case 2: {
                                                        phi_6425_ = vec4<f32>(_e876_.x, _e876_.y, _e2484_.member_6_, _e876_.w);
                                                        break;
                                                    }
                                                    default: {
                                                        phi_6425_ = vec4<f32>(_e876_.x, _e876_.y, _e876_.z, _e2484_.member_6_);
                                                        break;
                                                    }
                                                }
                                                let _e2652_ = phi_6425_;
                                                if _e158_ {
                                                    phi_10756_ = _e1647_;
                                                    phi_8756_ = _e866_;
                                                    phi_8757_ = _e870_;
                                                    phi_8758_ = _e874_;
                                                    phi_8759_ = _e878_;
                                                    phi_8760_ = _e882_;
                                                    phi_8761_ = _e886_;
                                                    phi_8762_ = _e890_;
                                                } else {
                                                    switch bitcast<i32>(_e896_) {
                                                        case 0: {
                                                            phi_6439_ = _e862_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6439_ = _e862_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6439_ = _e862_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6439_ = _e862_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2659_ = phi_6439_;
                                                    switch bitcast<i32>(_e896_) {
                                                        case 0: {
                                                            phi_6450_ = _e890_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6450_ = _e890_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6450_ = _e890_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6450_ = _e890_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2666_ = phi_6450_;
                                                    switch bitcast<i32>(_e896_) {
                                                        case 0: {
                                                            phi_6461_ = _e886_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6461_ = _e886_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6461_ = _e886_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6461_ = _e886_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2673_ = phi_6461_;
                                                    switch bitcast<i32>(_e896_) {
                                                        case 0: {
                                                            phi_6472_ = _e882_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6472_ = _e882_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6472_ = _e882_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6472_ = _e882_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2680_ = phi_6472_;
                                                    switch bitcast<i32>(_e896_) {
                                                        case 0: {
                                                            phi_6483_ = _e878_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6483_ = _e878_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6483_ = _e878_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6483_ = _e878_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2687_ = phi_6483_;
                                                    switch bitcast<i32>(_e896_) {
                                                        case 0: {
                                                            phi_6494_ = _e874_.x;
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_6494_ = _e874_.y;
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_6494_ = _e874_.z;
                                                            break;
                                                        }
                                                        default: {
                                                            phi_6494_ = _e874_.w;
                                                            break;
                                                        }
                                                    }
                                                    let _e2694_ = phi_6494_;
                                                    if _e385_ {
                                                        phi_6505_ = type_20_(_e927_, (_e1598_ * ((_e958_ * _e1430_) + (_e989_ * _e1553_))));
                                                    } else {
                                                        phi_6505_ = type_20_(1f, 0f);
                                                    }
                                                    let _e2701_ = phi_6505_;
                                                    if _e1609_ {
                                                    } else {
                                                        phi_10754_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e1608_] = _e2701_.member;
                                                    if _e1612_ {
                                                    } else {
                                                        phi_10754_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e1611_] = _e2701_.member_1_;
                                                    workgroupBarrier();
                                                    phi_6524_ = 1u;
                                                    phi_6527_ = _e2701_;
                                                    loop {
                                                        let _e2705_ = phi_6524_;
                                                        let _e2707_ = phi_6527_;
                                                        local_2_ = _e2707_;
                                                        local_3_ = _e2707_;
                                                        let _e2708_ = (_e2705_ < 256u);
                                                        if _e2708_ {
                                                            if (_e1608_ >= _e2705_) {
                                                                let _e2711_ = ((_e1608_ - _e2705_) & 255u);
                                                                if (_e2711_ < 512u) {
                                                                } else {
                                                                    phi_10483_ = true;
                                                                    break;
                                                                }
                                                                let _e2714_ = scan_scratch[_e2711_];
                                                                let _e2715_ = (256u + _e2711_);
                                                                if (_e2715_ < 512u) {
                                                                } else {
                                                                    phi_10483_ = true;
                                                                    break;
                                                                }
                                                                let _e2718_ = scan_scratch[_e2715_];
                                                                phi_6565_ = type_20_((_e2707_.member * _e2714_), ((_e2707_.member * _e2718_) + _e2707_.member_1_));
                                                            } else {
                                                                phi_6565_ = _e2707_;
                                                            }
                                                            let _e2726_ = phi_6565_;
                                                            workgroupBarrier();
                                                            if _e1609_ {
                                                            } else {
                                                                phi_10483_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1608_] = _e2726_.member;
                                                            if _e1612_ {
                                                            } else {
                                                                phi_10483_ = true;
                                                                break;
                                                            }
                                                            scan_scratch[_e1611_] = _e2726_.member_1_;
                                                            workgroupBarrier();
                                                            phi_6525_ = (_e2705_ << bitcast<u32>(1i));
                                                            phi_6528_ = _e2726_;
                                                        } else {
                                                            phi_6525_ = u32();
                                                            phi_6528_ = type_20_();
                                                        }
                                                        let _e2732_ = phi_6525_;
                                                        let _e2734_ = phi_6528_;
                                                        phi_6524_ = _e2732_;
                                                        phi_6527_ = _e2734_;
                                                        phi_10483_ = _e1647_;
                                                        if !(_e2708_) {
                                                            break;
                                                        }
                                                    }
                                                    let _e2737_ = phi_10483_;
                                                    phi_10754_ = _e2737_;
                                                    if _e2737_ {
                                                        break;
                                                    }
                                                    let _e2739_ = local_2_;
                                                    let _e2742_ = local_3_;
                                                    let _e2746_ = bitcast<u32>(((_e2739_.member * _e2666_) + _e2742_.member_1_));
                                                    let _e2747_ = (_e2746_ & 2139095040u);
                                                    if (_e2747_ == 2139095040u) {
                                                        phi_6599_ = true;
                                                    } else {
                                                        phi_6599_ = (_e2747_ == 0u);
                                                    }
                                                    let _e2751_ = phi_6599_;
                                                    let _e2753_ = bitcast<f32>(select(_e2746_, 0u, _e2751_));
                                                    if _e1664_ {
                                                        if (_e391_ <= 256u) {
                                                            phi_6614_ = (_e391_ - 1u);
                                                        } else {
                                                            phi_6614_ = 255u;
                                                        }
                                                        let _e2757_ = phi_6614_;
                                                        if (_e2757_ < 512u) {
                                                        } else {
                                                            phi_10754_ = true;
                                                            break;
                                                        }
                                                        let _e2760_ = scan_scratch[_e2757_];
                                                        let _e2761_ = (256u + _e2757_);
                                                        if (_e2761_ < 512u) {
                                                        } else {
                                                            phi_10754_ = true;
                                                            break;
                                                        }
                                                        let _e2764_ = scan_scratch[_e2761_];
                                                        let _e2767_ = bitcast<u32>(((_e2760_ * _e2666_) + _e2764_));
                                                        let _e2768_ = (_e2767_ & 2139095040u);
                                                        if (_e2768_ == 2139095040u) {
                                                            phi_6642_ = true;
                                                        } else {
                                                            phi_6642_ = (_e2768_ == 0u);
                                                        }
                                                        let _e2772_ = phi_6642_;
                                                        phi_6648_ = bitcast<f32>(select(_e2767_, 0u, _e2772_));
                                                    } else {
                                                        phi_6648_ = _e2666_;
                                                    }
                                                    let _e2776_ = phi_6648_;
                                                    workgroupBarrier();
                                                    let _e2777_ = bitcast<u32>(_e2753_);
                                                    let _e2778_ = (_e2777_ & 2139095040u);
                                                    let _e2779_ = (_e2778_ == 2139095040u);
                                                    if _e2779_ {
                                                        if ((_e2777_ & 2147483647u) > 2139095040u) {
                                                            phi_6715_ = 0f;
                                                        } else {
                                                            if ((_e2777_ & 2147483648u) == 0u) {
                                                                phi_6714_ = 1000000000f;
                                                            } else {
                                                                phi_6714_ = -1000000000f;
                                                            }
                                                            let _e2796_ = phi_6714_;
                                                            phi_6715_ = _e2796_;
                                                        }
                                                        let _e2798_ = phi_6715_;
                                                        phi_6774_ = _e2798_;
                                                    } else {
                                                        if (_e2753_ < -1000000000f) {
                                                            phi_6773_ = -1000000000f;
                                                        } else {
                                                            if (_e2753_ > 1000000000f) {
                                                                phi_6772_ = 1000000000f;
                                                            } else {
                                                                if _e2779_ {
                                                                    phi_6766_ = true;
                                                                } else {
                                                                    phi_6766_ = (_e2778_ == 0u);
                                                                }
                                                                let _e2784_ = phi_6766_;
                                                                phi_6772_ = bitcast<f32>(select(_e2777_, 0u, _e2784_));
                                                            }
                                                            let _e2788_ = phi_6772_;
                                                            phi_6773_ = _e2788_;
                                                        }
                                                        let _e2790_ = phi_6773_;
                                                        phi_6774_ = _e2790_;
                                                    }
                                                    let _e2800_ = phi_6774_;
                                                    let _e2801_ = bitcast<u32>(_e2776_);
                                                    let _e2802_ = (_e2801_ & 2139095040u);
                                                    let _e2803_ = (_e2802_ == 2139095040u);
                                                    if _e2803_ {
                                                        if ((_e2801_ & 2147483647u) > 2139095040u) {
                                                            phi_6841_ = 0f;
                                                        } else {
                                                            if ((_e2801_ & 2147483648u) == 0u) {
                                                                phi_6840_ = 1000000000f;
                                                            } else {
                                                                phi_6840_ = -1000000000f;
                                                            }
                                                            let _e2820_ = phi_6840_;
                                                            phi_6841_ = _e2820_;
                                                        }
                                                        let _e2822_ = phi_6841_;
                                                        phi_6900_ = _e2822_;
                                                    } else {
                                                        if (_e2776_ < -1000000000f) {
                                                            phi_6899_ = -1000000000f;
                                                        } else {
                                                            if (_e2776_ > 1000000000f) {
                                                                phi_6898_ = 1000000000f;
                                                            } else {
                                                                if _e2803_ {
                                                                    phi_6892_ = true;
                                                                } else {
                                                                    phi_6892_ = (_e2802_ == 0u);
                                                                }
                                                                let _e2808_ = phi_6892_;
                                                                phi_6898_ = bitcast<f32>(select(_e2801_, 0u, _e2808_));
                                                            }
                                                            let _e2812_ = phi_6898_;
                                                            phi_6899_ = _e2812_;
                                                        }
                                                        let _e2814_ = phi_6899_;
                                                        phi_6900_ = _e2814_;
                                                    }
                                                    let _e2824_ = phi_6900_;
                                                    if _e385_ {
                                                        let _e2825_ = bitcast<u32>(_e2659_);
                                                        let _e2826_ = (_e2825_ & 2139095040u);
                                                        let _e2827_ = (_e2826_ == 2139095040u);
                                                        if _e2827_ {
                                                            if ((_e2825_ & 2147483647u) > 2139095040u) {
                                                                phi_6970_ = 0f;
                                                            } else {
                                                                if ((_e2825_ & 2147483648u) == 0u) {
                                                                    phi_6969_ = 64f;
                                                                } else {
                                                                    phi_6969_ = -64f;
                                                                }
                                                                let _e2844_ = phi_6969_;
                                                                phi_6970_ = _e2844_;
                                                            }
                                                            let _e2846_ = phi_6970_;
                                                            phi_7029_ = _e2846_;
                                                        } else {
                                                            if (_e2659_ < -64f) {
                                                                phi_7028_ = -64f;
                                                            } else {
                                                                if (_e2659_ > 64f) {
                                                                    phi_7027_ = 64f;
                                                                } else {
                                                                    if _e2827_ {
                                                                        phi_7021_ = true;
                                                                    } else {
                                                                        phi_7021_ = (_e2826_ == 0u);
                                                                    }
                                                                    let _e2832_ = phi_7021_;
                                                                    phi_7027_ = bitcast<f32>(select(_e2825_, 0u, _e2832_));
                                                                }
                                                                let _e2836_ = phi_7027_;
                                                                phi_7028_ = _e2836_;
                                                            }
                                                            let _e2838_ = phi_7028_;
                                                            phi_7029_ = _e2838_;
                                                        }
                                                        let _e2848_ = phi_7029_;
                                                        let _e2849_ = bitcast<u32>(_e2800_);
                                                        let _e2850_ = (_e2849_ & 2139095040u);
                                                        let _e2851_ = (_e2850_ == 2139095040u);
                                                        if _e2851_ {
                                                            if ((_e2849_ & 2147483647u) > 2139095040u) {
                                                                phi_7095_ = 0f;
                                                            } else {
                                                                if ((_e2849_ & 2147483648u) == 0u) {
                                                                    phi_7094_ = 1000000000f;
                                                                } else {
                                                                    phi_7094_ = 0f;
                                                                }
                                                                let _e2868_ = phi_7094_;
                                                                phi_7095_ = _e2868_;
                                                            }
                                                            let _e2870_ = phi_7095_;
                                                            phi_7154_ = _e2870_;
                                                        } else {
                                                            if (_e2800_ < 0f) {
                                                                phi_7153_ = 0f;
                                                            } else {
                                                                if (_e2800_ > 1000000000f) {
                                                                    phi_7152_ = 1000000000f;
                                                                } else {
                                                                    if _e2851_ {
                                                                        phi_7146_ = true;
                                                                    } else {
                                                                        phi_7146_ = (_e2850_ == 0u);
                                                                    }
                                                                    let _e2856_ = phi_7146_;
                                                                    phi_7152_ = bitcast<f32>(select(_e2849_, 0u, _e2856_));
                                                                }
                                                                let _e2860_ = phi_7152_;
                                                                phi_7153_ = _e2860_;
                                                            }
                                                            let _e2862_ = phi_7153_;
                                                            phi_7154_ = _e2862_;
                                                        }
                                                        let _e2872_ = phi_7154_;
                                                        let _e2873_ = (_e2872_ - _e1051_);
                                                        let _e2876_ = (select(0f, _e2873_, (_e2873_ > 0f)) + _e1082_);
                                                        let _e2877_ = bitcast<u32>(_e2876_);
                                                        if ((_e2877_ & 2147483647u) > 2139095040u) {
                                                            phi_7215_ = f32();
                                                            phi_7216_ = true;
                                                        } else {
                                                            let _e2880_ = (_e2876_ <= 0f);
                                                            if _e2880_ {
                                                                phi_7214_ = f32();
                                                            } else {
                                                                let _e2881_ = (_e2877_ & 2139095040u);
                                                                if (_e2881_ != 2139095040u) {
                                                                    let _e2883_ = (_e2881_ == 0u);
                                                                    if _e2883_ {
                                                                        phi_7192_ = bitcast<u32>((_e2876_ * 16777216f));
                                                                    } else {
                                                                        phi_7192_ = _e2877_;
                                                                    }
                                                                    let _e2887_ = phi_7192_;
                                                                    let _e2897_ = bitcast<f32>(((_e2887_ & 8388607u) | 1065353216u));
                                                                    let _e2898_ = (_e2897_ - 1f);
                                                                    phi_7213_ = ((f32(((bitcast<i32>(((_e2887_ >> bitcast<u32>(23u)) & 255u)) - 127i) + select(0i, -24i, _e2883_))) + _e2898_) + ((_e2898_ * (2f - _e2897_)) * (0.4407808f + (_e2898_ * (-0.24266946f + (_e2898_ * 0.08161574f))))));
                                                                } else {
                                                                    phi_7213_ = 128f;
                                                                }
                                                                let _e2910_ = phi_7213_;
                                                                phi_7214_ = _e2910_;
                                                            }
                                                            let _e2912_ = phi_7214_;
                                                            phi_7215_ = _e2912_;
                                                            phi_7216_ = _e2880_;
                                                        }
                                                        let _e2914_ = phi_7215_;
                                                        let _e2916_ = phi_7216_;
                                                        let _e2918_ = (select(_e2914_, -126f, _e2916_) - _e1113_);
                                                        let _e2922_ = (_e1175_ - (_e1144_ * select(0f, _e2918_, (_e2918_ > 0f))));
                                                        let _e2923_ = bitcast<u32>(_e2922_);
                                                        let _e2924_ = (_e2923_ & 2139095040u);
                                                        let _e2925_ = (_e2924_ == 2139095040u);
                                                        if _e2925_ {
                                                            if ((_e2923_ & 2147483647u) > 2139095040u) {
                                                                phi_7294_ = 0f;
                                                            } else {
                                                                if ((_e2923_ & 2147483648u) == 0u) {
                                                                    phi_7293_ = 4f;
                                                                } else {
                                                                    phi_7293_ = -5f;
                                                                }
                                                                let _e2942_ = phi_7293_;
                                                                phi_7294_ = _e2942_;
                                                            }
                                                            let _e2944_ = phi_7294_;
                                                            phi_7353_ = _e2944_;
                                                        } else {
                                                            if (_e2922_ < -5f) {
                                                                phi_7352_ = -5f;
                                                            } else {
                                                                if (_e2922_ > 4f) {
                                                                    phi_7351_ = 4f;
                                                                } else {
                                                                    if _e2925_ {
                                                                        phi_7345_ = true;
                                                                    } else {
                                                                        phi_7345_ = (_e2924_ == 0u);
                                                                    }
                                                                    let _e2930_ = phi_7345_;
                                                                    phi_7351_ = bitcast<f32>(select(_e2923_, 0u, _e2930_));
                                                                }
                                                                let _e2934_ = phi_7351_;
                                                                phi_7352_ = _e2934_;
                                                            }
                                                            let _e2936_ = phi_7352_;
                                                            phi_7353_ = _e2936_;
                                                        }
                                                        let _e2946_ = phi_7353_;
                                                        let _e2948_ = select(-5f, _e2946_, (_e2946_ >= -5f));
                                                        let _e2950_ = select(5f, _e2948_, (_e2948_ <= 5f));
                                                        let _e2952_ = bitcast<u32>((_e2950_ + 12582912f));
                                                        let _e2956_ = (_e2950_ - f32((bitcast<i32>(_e2952_) - 1262485504i)));
                                                        let _e2977_ = ((((bitcast<f32>(((_e2952_ + 127u) << bitcast<u32>(23u))) * (1f + ((0.6931472f + ((0.24022108f + ((0.05550411f + ((0.009675892f + (0.0013333558f * _e2956_)) * _e2956_)) * _e2956_)) * _e2956_)) * _e2956_))) * (1f + (_e1206_ * _e2848_))) * _e1430_) + (_e1237_ * _e2800_));
                                                        let _e2978_ = bitcast<u32>(_e2977_);
                                                        let _e2979_ = (_e2978_ & 2139095040u);
                                                        let _e2980_ = (_e2979_ == 2139095040u);
                                                        if _e2980_ {
                                                            if ((_e2978_ & 2147483647u) > 2139095040u) {
                                                                phi_7456_ = 0f;
                                                            } else {
                                                                if ((_e2978_ & 2147483648u) == 0u) {
                                                                    phi_7455_ = 1000000000f;
                                                                } else {
                                                                    phi_7455_ = -1000000000f;
                                                                }
                                                                let _e2997_ = phi_7455_;
                                                                phi_7456_ = _e2997_;
                                                            }
                                                            let _e2999_ = phi_7456_;
                                                            phi_7515_ = _e2999_;
                                                        } else {
                                                            if (_e2977_ < -1000000000f) {
                                                                phi_7514_ = -1000000000f;
                                                            } else {
                                                                if (_e2977_ > 1000000000f) {
                                                                    phi_7513_ = 1000000000f;
                                                                } else {
                                                                    if _e2980_ {
                                                                        phi_7507_ = true;
                                                                    } else {
                                                                        phi_7507_ = (_e2979_ == 0u);
                                                                    }
                                                                    let _e2985_ = phi_7507_;
                                                                    phi_7513_ = bitcast<f32>(select(_e2978_, 0u, _e2985_));
                                                                }
                                                                let _e2989_ = phi_7513_;
                                                                phi_7514_ = _e2989_;
                                                            }
                                                            let _e2991_ = phi_7514_;
                                                            phi_7515_ = _e2991_;
                                                        }
                                                        let _e3001_ = phi_7515_;
                                                        phi_7516_ = _e3001_;
                                                    } else {
                                                        phi_7516_ = 0f;
                                                    }
                                                    let _e3003_ = phi_7516_;
                                                    let _e3004_ = bitcast<u32>(_e3003_);
                                                    let _e3005_ = (_e3004_ & 2139095040u);
                                                    let _e3006_ = (_e3005_ == 2139095040u);
                                                    if _e3006_ {
                                                        if ((_e3004_ & 2147483647u) > 2139095040u) {
                                                            phi_7583_ = 0f;
                                                        } else {
                                                            if ((_e3004_ & 2147483648u) == 0u) {
                                                                phi_7582_ = 1000000f;
                                                            } else {
                                                                phi_7582_ = -1000000f;
                                                            }
                                                            let _e3023_ = phi_7582_;
                                                            phi_7583_ = _e3023_;
                                                        }
                                                        let _e3025_ = phi_7583_;
                                                        phi_7642_ = _e3025_;
                                                    } else {
                                                        if (_e3003_ < -1000000f) {
                                                            phi_7641_ = -1000000f;
                                                        } else {
                                                            if (_e3003_ > 1000000f) {
                                                                phi_7640_ = 1000000f;
                                                            } else {
                                                                if _e3006_ {
                                                                    phi_7634_ = true;
                                                                } else {
                                                                    phi_7634_ = (_e3005_ == 0u);
                                                                }
                                                                let _e3011_ = phi_7634_;
                                                                phi_7640_ = bitcast<f32>(select(_e3004_, 0u, _e3011_));
                                                            }
                                                            let _e3015_ = phi_7640_;
                                                            phi_7641_ = _e3015_;
                                                        }
                                                        let _e3017_ = phi_7641_;
                                                        phi_7642_ = _e3017_;
                                                    }
                                                    let _e3027_ = phi_7642_;
                                                    let _e3028_ = (_e3027_ * _e1268_);
                                                    let _e3033_ = select(0f, _e3028_, (bitcast<f32>((bitcast<u32>(_e3028_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                    let _e3035_ = select(_e3033_, -4096f, (_e3033_ < -4096f));
                                                    let _e3037_ = select(_e3035_, 4096f, (_e3035_ > 4096f));
                                                    if _e1949_ {
                                                        phi_7678_ = 0u;
                                                    } else {
                                                        if (_e391_ <= 256u) {
                                                            phi_7677_ = (_e391_ - 1u);
                                                        } else {
                                                            phi_7677_ = 255u;
                                                        }
                                                        let _e3041_ = phi_7677_;
                                                        phi_7678_ = _e3041_;
                                                    }
                                                    let _e3043_ = phi_7678_;
                                                    if _e1956_ {
                                                    } else {
                                                        phi_10754_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e133_] = _e3027_;
                                                    if _e1959_ {
                                                    } else {
                                                        phi_10754_ = true;
                                                        break;
                                                    }
                                                    scan_scratch[_e1958_] = _e3037_;
                                                    if _e1961_ {
                                                        let _e3044_ = bitcast<u32>(_e2680_);
                                                        let _e3045_ = (_e3044_ & 2139095040u);
                                                        let _e3046_ = (_e3045_ == 2139095040u);
                                                        if _e3046_ {
                                                            if ((_e3044_ & 2147483647u) > 2139095040u) {
                                                                phi_7762_ = 0f;
                                                            } else {
                                                                if ((_e3044_ & 2147483648u) == 0u) {
                                                                    phi_7761_ = 1000000f;
                                                                } else {
                                                                    phi_7761_ = -1000000f;
                                                                }
                                                                let _e3063_ = phi_7761_;
                                                                phi_7762_ = _e3063_;
                                                            }
                                                            let _e3065_ = phi_7762_;
                                                            phi_7821_ = _e3065_;
                                                        } else {
                                                            if (_e2680_ < -1000000f) {
                                                                phi_7820_ = -1000000f;
                                                            } else {
                                                                if (_e2680_ > 1000000f) {
                                                                    phi_7819_ = 1000000f;
                                                                } else {
                                                                    if _e3046_ {
                                                                        phi_7813_ = true;
                                                                    } else {
                                                                        phi_7813_ = (_e3045_ == 0u);
                                                                    }
                                                                    let _e3051_ = phi_7813_;
                                                                    phi_7819_ = bitcast<f32>(select(_e3044_, 0u, _e3051_));
                                                                }
                                                                let _e3055_ = phi_7819_;
                                                                phi_7820_ = _e3055_;
                                                            }
                                                            let _e3057_ = phi_7820_;
                                                            phi_7821_ = _e3057_;
                                                        }
                                                        let _e3067_ = phi_7821_;
                                                        halo[0] = _e3067_;
                                                        let _e3073_ = select(0f, _e2673_, (bitcast<f32>((bitcast<u32>(_e2673_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                        let _e3075_ = select(_e3073_, -4096f, (_e3073_ < -4096f));
                                                        halo[1] = select(_e3075_, 4096f, (_e3075_ > 4096f));
                                                        let _e3079_ = bitcast<u32>(_e2694_);
                                                        let _e3080_ = (_e3079_ & 2139095040u);
                                                        let _e3081_ = (_e3080_ == 2139095040u);
                                                        if _e3081_ {
                                                            if ((_e3079_ & 2147483647u) > 2139095040u) {
                                                                phi_7914_ = 0f;
                                                            } else {
                                                                if ((_e3079_ & 2147483648u) == 0u) {
                                                                    phi_7913_ = 1000000f;
                                                                } else {
                                                                    phi_7913_ = -1000000f;
                                                                }
                                                                let _e3098_ = phi_7913_;
                                                                phi_7914_ = _e3098_;
                                                            }
                                                            let _e3100_ = phi_7914_;
                                                            phi_7973_ = _e3100_;
                                                        } else {
                                                            if (_e2694_ < -1000000f) {
                                                                phi_7972_ = -1000000f;
                                                            } else {
                                                                if (_e2694_ > 1000000f) {
                                                                    phi_7971_ = 1000000f;
                                                                } else {
                                                                    if _e3081_ {
                                                                        phi_7965_ = true;
                                                                    } else {
                                                                        phi_7965_ = (_e3080_ == 0u);
                                                                    }
                                                                    let _e3086_ = phi_7965_;
                                                                    phi_7971_ = bitcast<f32>(select(_e3079_, 0u, _e3086_));
                                                                }
                                                                let _e3090_ = phi_7971_;
                                                                phi_7972_ = _e3090_;
                                                            }
                                                            let _e3092_ = phi_7972_;
                                                            phi_7973_ = _e3092_;
                                                        }
                                                        let _e3102_ = phi_7973_;
                                                        halo[3] = _e3102_;
                                                    }
                                                    workgroupBarrier();
                                                    if _e1961_ {
                                                        let _e3110_ = halo[0];
                                                        phi_7990_ = _e3110_;
                                                    } else {
                                                        let _e3105_ = ((_e133_ - 1u) & 255u);
                                                        if (_e3105_ < 512u) {
                                                        } else {
                                                            phi_10754_ = true;
                                                            break;
                                                        }
                                                        let _e3108_ = scan_scratch[_e3105_];
                                                        phi_7990_ = _e3108_;
                                                    }
                                                    let _e3112_ = phi_7990_;
                                                    if _e1961_ {
                                                        let _e3124_ = halo[3];
                                                        phi_8013_ = _e3124_;
                                                    } else {
                                                        if (_e133_ == 1u) {
                                                            let _e3120_ = halo[0];
                                                            phi_8012_ = _e3120_;
                                                        } else {
                                                            let _e3115_ = ((_e133_ - 2u) & 255u);
                                                            if (_e3115_ < 512u) {
                                                            } else {
                                                                phi_10754_ = true;
                                                                break;
                                                            }
                                                            let _e3118_ = scan_scratch[_e3115_];
                                                            phi_8012_ = _e3118_;
                                                        }
                                                        let _e3122_ = phi_8012_;
                                                        phi_8013_ = _e3122_;
                                                    }
                                                    let _e3126_ = phi_8013_;
                                                    if _e1961_ {
                                                        let _e3134_ = halo[1];
                                                        phi_8030_ = _e3134_;
                                                    } else {
                                                        let _e3129_ = (256u + ((_e133_ - 1u) & 255u));
                                                        if (_e3129_ < 512u) {
                                                        } else {
                                                            phi_10754_ = true;
                                                            break;
                                                        }
                                                        let _e3132_ = scan_scratch[_e3129_];
                                                        phi_8030_ = _e3132_;
                                                    }
                                                    let _e3136_ = phi_8030_;
                                                    if _e1664_ {
                                                        if (_e3043_ < 512u) {
                                                        } else {
                                                            phi_10754_ = true;
                                                            break;
                                                        }
                                                        let _e3141_ = scan_scratch[_e3043_];
                                                        phi_8044_ = _e3141_;
                                                    } else {
                                                        let _e3138_ = halo[0];
                                                        phi_8044_ = _e3138_;
                                                    }
                                                    let _e3143_ = phi_8044_;
                                                    if _e2062_ {
                                                        let _e3151_ = (_e3043_ - 1u);
                                                        if (_e3151_ < 512u) {
                                                        } else {
                                                            phi_10754_ = true;
                                                            break;
                                                        }
                                                        let _e3154_ = scan_scratch[_e3151_];
                                                        phi_8066_ = _e3154_;
                                                    } else {
                                                        if (_e391_ == 1u) {
                                                            let _e3148_ = halo[0];
                                                            phi_8065_ = _e3148_;
                                                        } else {
                                                            let _e3146_ = halo[3];
                                                            phi_8065_ = _e3146_;
                                                        }
                                                        let _e3150_ = phi_8065_;
                                                        phi_8066_ = _e3150_;
                                                    }
                                                    let _e3156_ = phi_8066_;
                                                    if _e1664_ {
                                                        let _e3159_ = (256u + _e3043_);
                                                        if (_e3159_ < 512u) {
                                                        } else {
                                                            phi_10754_ = true;
                                                            break;
                                                        }
                                                        let _e3162_ = scan_scratch[_e3159_];
                                                        phi_8081_ = _e3162_;
                                                    } else {
                                                        let _e3158_ = halo[1];
                                                        phi_8081_ = _e3158_;
                                                    }
                                                    let _e3164_ = phi_8081_;
                                                    workgroupBarrier();
                                                    if _e385_ {
                                                        let _e3169_ = select(0f, _e3136_, (bitcast<f32>((bitcast<u32>(_e3136_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                        let _e3171_ = select(_e3169_, -4096f, (_e3169_ < -4096f));
                                                        let _e3173_ = select(_e3171_, 4096f, (_e3171_ > 4096f));
                                                        let _e3178_ = select(0f, _e3037_, (bitcast<f32>((bitcast<u32>(_e3037_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                                        let _e3180_ = select(_e3178_, -4096f, (_e3178_ < -4096f));
                                                        let _e3182_ = select(_e3180_, 4096f, (_e3180_ > 4096f));
                                                        let _e3183_ = (_e3182_ * _e3182_);
                                                        let _e3184_ = (_e3173_ * _e3173_);
                                                        let _e3185_ = (1f + _e3183_);
                                                        let _e3186_ = (1f + _e3184_);
                                                        if (_e3185_ != _e3185_) {
                                                            phi_9857_ = true;
                                                        } else {
                                                            phi_9857_ = (0.000000000001f >= _e3185_);
                                                        }
                                                        let _e3190_ = phi_9857_;
                                                        let _e3191_ = select(_e3185_, 0.000000000001f, _e3190_);
                                                        let _e3192_ = (0.5f * _e3191_);
                                                        let _e3197_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e3191_) >> bitcast<u32>(1i))));
                                                        let _e3201_ = (_e3197_ * (1.5f - (_e3192_ * (_e3197_ * _e3197_))));
                                                        let _e3205_ = (_e3201_ * (1.5f - (_e3192_ * (_e3201_ * _e3201_))));
                                                        let _e3209_ = (_e3205_ * (1.5f - (_e3192_ * (_e3205_ * _e3205_))));
                                                        if (_e3186_ != _e3186_) {
                                                            phi_9872_ = true;
                                                        } else {
                                                            phi_9872_ = (0.000000000001f >= _e3186_);
                                                        }
                                                        let _e3213_ = phi_9872_;
                                                        let _e3214_ = select(_e3186_, 0.000000000001f, _e3213_);
                                                        let _e3215_ = (0.5f * _e3214_);
                                                        let _e3220_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e3214_) >> bitcast<u32>(1i))));
                                                        let _e3224_ = (_e3220_ * (1.5f - (_e3215_ * (_e3220_ * _e3220_))));
                                                        let _e3228_ = (_e3224_ * (1.5f - (_e3215_ * (_e3224_ * _e3224_))));
                                                        let _e3232_ = (_e3228_ * (1.5f - (_e3215_ * (_e3228_ * _e3228_))));
                                                        let _e3233_ = (_e3185_ * _e3209_);
                                                        let _e3234_ = (_e3186_ * _e3232_);
                                                        let _e3235_ = (_e3233_ + 1f);
                                                        let _e3238_ = bitcast<f32>((2129859011u - bitcast<u32>(_e3235_)));
                                                        let _e3242_ = (_e3238_ + (_e3238_ * (1f - (_e3235_ * _e3238_))));
                                                        let _e3246_ = (_e3242_ + (_e3242_ * (1f - (_e3235_ * _e3242_))));
                                                        let _e3251_ = (_e3183_ * (_e3246_ + (_e3246_ * (1f - (_e3235_ * _e3246_)))));
                                                        let _e3252_ = (_e3234_ + 1f);
                                                        let _e3255_ = bitcast<f32>((2129859011u - bitcast<u32>(_e3252_)));
                                                        let _e3259_ = (_e3255_ + (_e3255_ * (1f - (_e3252_ * _e3255_))));
                                                        let _e3263_ = (_e3259_ + (_e3259_ * (1f - (_e3252_ * _e3259_))));
                                                        let _e3268_ = (_e3184_ * (_e3263_ + (_e3263_ * (1f - (_e3252_ * _e3263_)))));
                                                        let _e3269_ = (_e3233_ + _e3234_);
                                                        let _e3272_ = bitcast<f32>((2129859011u - bitcast<u32>(_e3269_)));
                                                        let _e3276_ = (_e3272_ + (_e3272_ * (1f - (_e3269_ * _e3272_))));
                                                        let _e3280_ = (_e3276_ + (_e3276_ * (1f - (_e3269_ * _e3276_))));
                                                        let _e3284_ = (_e3280_ + (_e3280_ * (1f - (_e3269_ * _e3280_))));
                                                        let _e3290_ = (((_e3182_ + _e3173_) * _e3284_) * (1f + (0.5f * (_e3209_ * _e3232_))));
                                                        let _e3291_ = (_e3251_ + _e3268_);
                                                        let _e3302_ = ((((((_e3291_ * (2f + _e3291_)) + ((_e3251_ * _e3268_) * (1f + _e3291_))) + (_e3182_ * _e3173_)) * _e3284_) * _e3209_) * _e3232_);
                                                        let _e3305_ = bitcast<f32>((bitcast<u32>(_e3173_) & 2147483647u));
                                                        let _e3308_ = bitcast<f32>((bitcast<u32>(_e3182_) & 2147483647u));
                                                        let _e3309_ = (_e3305_ != _e3305_);
                                                        if _e3309_ {
                                                            phi_9887_ = true;
                                                        } else {
                                                            phi_9887_ = (_e3308_ >= _e3305_);
                                                        }
                                                        let _e3312_ = phi_9887_;
                                                        if (select(_e3305_, _e3308_, _e3312_) <= 0f) {
                                                            phi_8287_ = 0f;
                                                            phi_8288_ = 0f;
                                                        } else {
                                                            let _e3316_ = select(_e3290_, -1f, (_e3290_ < -1f));
                                                            let _e3320_ = select(_e3302_, 0f, (_e3302_ < 0f));
                                                            phi_8287_ = select(_e3320_, 1f, (_e3320_ > 1f));
                                                            phi_8288_ = select(_e3316_, 1f, (_e3316_ > 1f));
                                                        }
                                                        let _e3324_ = phi_8287_;
                                                        let _e3326_ = phi_8288_;
                                                        if (_e1330_ > 0f) {
                                                            if _e3309_ {
                                                                phi_9902_ = true;
                                                            } else {
                                                                phi_9902_ = (_e3308_ >= _e3305_);
                                                            }
                                                            let _e3330_ = phi_9902_;
                                                            let _e3331_ = select(_e3305_, _e3308_, _e3330_);
                                                            if (_e3331_ <= 0f) {
                                                                phi_8521_ = type_21_(0f, 0f, 0f);
                                                                phi_8522_ = type_21_();
                                                                phi_8523_ = true;
                                                            } else {
                                                                let _e3333_ = (_e3173_ != _e3173_);
                                                                if _e3333_ {
                                                                    phi_9917_ = true;
                                                                } else {
                                                                    phi_9917_ = (_e3182_ <= _e3173_);
                                                                }
                                                                let _e3336_ = phi_9917_;
                                                                let _e3337_ = select(_e3173_, _e3182_, _e3336_);
                                                                if _e3333_ {
                                                                    phi_9932_ = true;
                                                                } else {
                                                                    phi_9932_ = (_e3182_ >= _e3173_);
                                                                }
                                                                let _e3340_ = phi_9932_;
                                                                let _e3341_ = select(_e3173_, _e3182_, _e3340_);
                                                                let _e3343_ = select(_e3337_, -1f, (_e3337_ < -1f));
                                                                let _e3345_ = select(_e3343_, 1f, (_e3343_ > 1f));
                                                                let _e3347_ = select(_e3341_, -1f, (_e3341_ < -1f));
                                                                let _e3349_ = select(_e3347_, 1f, (_e3347_ > 1f));
                                                                let _e3350_ = (_e3349_ - _e3345_);
                                                                if (_e3350_ != _e3350_) {
                                                                    phi_9947_ = true;
                                                                } else {
                                                                    phi_9947_ = (0f >= _e3350_);
                                                                }
                                                                let _e3354_ = phi_9947_;
                                                                let _e3355_ = select(_e3350_, 0f, _e3354_);
                                                                let _e3356_ = (_e3349_ + _e3345_);
                                                                let _e3357_ = (0.5f * _e3356_);
                                                                let _e3358_ = (0.5f * _e3350_);
                                                                let _e3359_ = (_e3357_ * _e3357_);
                                                                let _e3360_ = (_e3358_ * _e3358_);
                                                                let _e3362_ = (1f - (_e3359_ + _e3360_));
                                                                let _e3366_ = ((_e3362_ * _e3362_) + ((4f * _e3359_) * _e3360_));
                                                                let _e3367_ = (_e3357_ * _e3362_);
                                                                let _e3368_ = (_e3367_ * _e3366_);
                                                                if (_e3331_ <= 1f) {
                                                                    let _e3440_ = (2f * _e3359_);
                                                                    let _e3446_ = (((_e3362_ - _e3440_) * _e3366_) + (_e3367_ * ((_e3356_ * 2f) * ((2f * _e3360_) - _e3362_))));
                                                                    let _e3454_ = (select(-1f, 1f, (_e3182_ >= _e3173_)) * (_e3357_ * (((_e3350_ * -1f) * _e3366_) + (_e3362_ * ((_e3350_ * 2f) * (_e3440_ - _e3362_))))));
                                                                    let _e3459_ = bitcast<u32>(_e3368_);
                                                                    let _e3460_ = (_e3459_ & 2139095040u);
                                                                    if (_e3460_ == 2139095040u) {
                                                                        phi_8443_ = true;
                                                                    } else {
                                                                        phi_8443_ = (_e3460_ == 0u);
                                                                    }
                                                                    let _e3464_ = phi_8443_;
                                                                    phi_8515_ = type_21_(bitcast<f32>(select(_e3459_, 0u, _e3464_)), (0.5f * (_e3446_ - _e3454_)), (0.5f * (_e3446_ + _e3454_)));
                                                                    phi_8516_ = type_21_();
                                                                    phi_8517_ = true;
                                                                } else {
                                                                    let _e3370_ = (_e3341_ - _e3337_);
                                                                    if (_e3355_ <= 0f) {
                                                                        phi_8508_ = type_21_();
                                                                        phi_8509_ = true;
                                                                    } else {
                                                                        let _e3372_ = (_e3370_ <= 0.000001f);
                                                                        if _e3372_ {
                                                                            phi_8507_ = type_21_();
                                                                        } else {
                                                                            if (_e3370_ != _e3370_) {
                                                                                phi_9962_ = true;
                                                                            } else {
                                                                                phi_9962_ = (0.000001f >= _e3370_);
                                                                            }
                                                                            let _e3376_ = phi_9962_;
                                                                            let _e3377_ = select(_e3370_, 0.000001f, _e3376_);
                                                                            let _e3380_ = bitcast<f32>((2129859011u - bitcast<u32>(_e3377_)));
                                                                            let _e3384_ = (_e3380_ + (_e3380_ * (1f - (_e3377_ * _e3380_))));
                                                                            let _e3388_ = (_e3384_ + (_e3384_ * (1f - (_e3377_ * _e3384_))));
                                                                            let _e3392_ = (_e3388_ + (_e3388_ * (1f - (_e3377_ * _e3388_))));
                                                                            let _e3394_ = (_e3368_ * (_e3355_ * _e3392_));
                                                                            if ((_e3182_ - _e3173_) >= 0f) {
                                                                                phi_8483_ = _e3392_;
                                                                            } else {
                                                                                phi_8483_ = -(_e3392_);
                                                                            }
                                                                            let _e3399_ = phi_8483_;
                                                                            if (_e3308_ >= 1f) {
                                                                                phi_9981_ = 0f;
                                                                            } else {
                                                                                let _e3401_ = (1f - _e3183_);
                                                                                phi_9981_ = (((_e3182_ * _e3401_) * _e3401_) * _e3401_);
                                                                            }
                                                                            let _e3406_ = phi_9981_;
                                                                            if (_e3305_ >= 1f) {
                                                                                phi_9996_ = 0f;
                                                                            } else {
                                                                                let _e3410_ = (1f - _e3184_);
                                                                                phi_9996_ = (((_e3173_ * _e3410_) * _e3410_) * _e3410_);
                                                                            }
                                                                            let _e3415_ = phi_9996_;
                                                                            let _e3418_ = bitcast<u32>(_e3394_);
                                                                            let _e3419_ = (_e3418_ & 2139095040u);
                                                                            if (_e3419_ == 2139095040u) {
                                                                                phi_8500_ = true;
                                                                            } else {
                                                                                phi_8500_ = (_e3419_ == 0u);
                                                                            }
                                                                            let _e3423_ = phi_8500_;
                                                                            phi_8507_ = type_21_(bitcast<f32>(select(_e3418_, 0u, _e3423_)), ((_e3394_ - _e3415_) * _e3399_), ((_e3406_ - _e3394_) * _e3399_));
                                                                        }
                                                                        let _e3428_ = phi_8507_;
                                                                        phi_8508_ = _e3428_;
                                                                        phi_8509_ = _e3372_;
                                                                    }
                                                                    let _e3430_ = phi_8508_;
                                                                    let _e3432_ = phi_8509_;
                                                                    if _e3432_ {
                                                                        phi_8514_ = type_21_(0f, 0f, 0f);
                                                                    } else {
                                                                        phi_8514_ = type_21_();
                                                                    }
                                                                    let _e3434_ = phi_8514_;
                                                                    phi_8515_ = _e3434_;
                                                                    phi_8516_ = _e3430_;
                                                                    phi_8517_ = _e3432_;
                                                                }
                                                                let _e3469_ = phi_8515_;
                                                                let _e3471_ = phi_8516_;
                                                                let _e3473_ = phi_8517_;
                                                                phi_8521_ = _e3469_;
                                                                phi_8522_ = _e3471_;
                                                                phi_8523_ = _e3473_;
                                                            }
                                                            let _e3475_ = phi_8521_;
                                                            let _e3477_ = phi_8522_;
                                                            let _e3479_ = phi_8523_;
                                                            if _e3479_ {
                                                                phi_8527_ = _e3475_;
                                                            } else {
                                                                phi_8527_ = _e3477_;
                                                            }
                                                            let _e3481_ = phi_8527_;
                                                            phi_8533_ = (((1f - _e1330_) * _e3326_) + (_e1330_ * _e3481_.member));
                                                        } else {
                                                            phi_8533_ = _e3326_;
                                                        }
                                                        let _e3488_ = phi_8533_;
                                                        let _e3491_ = bitcast<u32>((_e3488_ + (_e1299_ * _e3324_)));
                                                        let _e3492_ = (_e3491_ & 2139095040u);
                                                        if (_e3492_ == 2139095040u) {
                                                            phi_8546_ = true;
                                                        } else {
                                                            phi_8546_ = (_e3492_ == 0u);
                                                        }
                                                        let _e3496_ = phi_8546_;
                                                        phi_8552_ = bitcast<f32>(select(_e3491_, 0u, _e3496_));
                                                    } else {
                                                        phi_8552_ = 0f;
                                                    }
                                                    let _e3500_ = phi_8552_;
                                                    if _e160_ {
                                                        if _e1956_ {
                                                        } else {
                                                            phi_10754_ = true;
                                                            break;
                                                        }
                                                        scan_scratch[_e133_] = _e3500_;
                                                        if _e1961_ {
                                                            let _e3518_ = bitcast<u32>(_e2687_);
                                                            let _e3519_ = (_e3518_ & 2139095040u);
                                                            if (_e3519_ == 2139095040u) {
                                                                phi_8576_ = true;
                                                            } else {
                                                                phi_8576_ = (_e3519_ == 0u);
                                                            }
                                                            let _e3523_ = phi_8576_;
                                                            halo[2] = bitcast<f32>(select(_e3518_, 0u, _e3523_));
                                                        }
                                                        workgroupBarrier();
                                                        if _e1961_ {
                                                            let _e3533_ = halo[2];
                                                            phi_8598_ = _e3533_;
                                                        } else {
                                                            let _e3528_ = ((_e133_ - 1u) & 255u);
                                                            if (_e3528_ < 512u) {
                                                            } else {
                                                                phi_10754_ = true;
                                                                break;
                                                            }
                                                            let _e3531_ = scan_scratch[_e3528_];
                                                            phi_8598_ = _e3531_;
                                                        }
                                                        let _e3535_ = phi_8598_;
                                                        if _e1664_ {
                                                            if (_e3043_ < 512u) {
                                                            } else {
                                                                phi_10754_ = true;
                                                                break;
                                                            }
                                                            let _e3540_ = scan_scratch[_e3043_];
                                                            phi_8612_ = _e3540_;
                                                        } else {
                                                            let _e3537_ = halo[2];
                                                            phi_8612_ = _e3537_;
                                                        }
                                                        let _e3542_ = phi_8612_;
                                                        workgroupBarrier();
                                                        if _e385_ {
                                                            let _e3553_ = bitcast<u32>((((1f - _e1361_) * (0.5f * (_e3500_ + _e3535_))) + (_e1361_ * (0.25f * ((_e3027_ + _e3126_) + (_e3112_ + _e3112_))))));
                                                            let _e3554_ = (_e3553_ & 2139095040u);
                                                            if (_e3554_ == 2139095040u) {
                                                                phi_8636_ = true;
                                                            } else {
                                                                phi_8636_ = (_e3554_ == 0u);
                                                            }
                                                            let _e3558_ = phi_8636_;
                                                            phi_8642_ = bitcast<f32>(select(_e3553_, 0u, _e3558_));
                                                        } else {
                                                            phi_8642_ = 0f;
                                                        }
                                                        let _e3562_ = phi_8642_;
                                                        phi_8671_ = type_22_(_e3562_, _e2800_, _e2824_, _e3164_, _e3143_, _e3542_, _e3156_);
                                                    } else {
                                                        if _e385_ {
                                                            let _e3507_ = bitcast<u32>((((1f - _e1361_) * _e3500_) + (_e1361_ * (0.5f * (_e3027_ + _e3112_)))));
                                                            let _e3508_ = (_e3507_ & 2139095040u);
                                                            if (_e3508_ == 2139095040u) {
                                                                phi_8663_ = true;
                                                            } else {
                                                                phi_8663_ = (_e3508_ == 0u);
                                                            }
                                                            let _e3512_ = phi_8663_;
                                                            phi_8669_ = bitcast<f32>(select(_e3507_, 0u, _e3512_));
                                                        } else {
                                                            phi_8669_ = 0f;
                                                        }
                                                        let _e3516_ = phi_8669_;
                                                        phi_8671_ = type_22_(_e3516_, _e2800_, _e2824_, _e3164_, _e3143_, 0f, _e3156_);
                                                    }
                                                    let _e3565_ = phi_8671_;
                                                    switch bitcast<i32>(_e896_) {
                                                        case 0: {
                                                            phi_8689_ = vec4<f32>(_e3565_.member, _e870_.y, _e870_.z, _e870_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_8689_ = vec4<f32>(_e870_.x, _e3565_.member, _e870_.z, _e870_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_8689_ = vec4<f32>(_e870_.x, _e870_.y, _e3565_.member, _e870_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_8689_ = vec4<f32>(_e870_.x, _e870_.y, _e870_.z, _e3565_.member);
                                                            break;
                                                        }
                                                    }
                                                    let _e3595_ = phi_8689_;
                                                    switch bitcast<i32>(_e896_) {
                                                        case 0: {
                                                            phi_8700_ = vec4<f32>(_e3565_.member_1_, _e866_.y, _e866_.z, _e866_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_8700_ = vec4<f32>(_e866_.x, _e3565_.member_1_, _e866_.z, _e866_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_8700_ = vec4<f32>(_e866_.x, _e866_.y, _e3565_.member_1_, _e866_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_8700_ = vec4<f32>(_e866_.x, _e866_.y, _e866_.z, _e3565_.member_1_);
                                                            break;
                                                        }
                                                    }
                                                    let _e3618_ = phi_8700_;
                                                    switch bitcast<i32>(_e896_) {
                                                        case 0: {
                                                            phi_8711_ = vec4<f32>(_e3565_.member_2_, _e890_.y, _e890_.z, _e890_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_8711_ = vec4<f32>(_e890_.x, _e3565_.member_2_, _e890_.z, _e890_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_8711_ = vec4<f32>(_e890_.x, _e890_.y, _e3565_.member_2_, _e890_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_8711_ = vec4<f32>(_e890_.x, _e890_.y, _e890_.z, _e3565_.member_2_);
                                                            break;
                                                        }
                                                    }
                                                    let _e3641_ = phi_8711_;
                                                    switch bitcast<i32>(_e896_) {
                                                        case 0: {
                                                            phi_8722_ = vec4<f32>(_e3565_.member_3_, _e886_.y, _e886_.z, _e886_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_8722_ = vec4<f32>(_e886_.x, _e3565_.member_3_, _e886_.z, _e886_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_8722_ = vec4<f32>(_e886_.x, _e886_.y, _e3565_.member_3_, _e886_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_8722_ = vec4<f32>(_e886_.x, _e886_.y, _e886_.z, _e3565_.member_3_);
                                                            break;
                                                        }
                                                    }
                                                    let _e3664_ = phi_8722_;
                                                    switch bitcast<i32>(_e896_) {
                                                        case 0: {
                                                            phi_8733_ = vec4<f32>(_e3565_.member_4_, _e882_.y, _e882_.z, _e882_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_8733_ = vec4<f32>(_e882_.x, _e3565_.member_4_, _e882_.z, _e882_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_8733_ = vec4<f32>(_e882_.x, _e882_.y, _e3565_.member_4_, _e882_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_8733_ = vec4<f32>(_e882_.x, _e882_.y, _e882_.z, _e3565_.member_4_);
                                                            break;
                                                        }
                                                    }
                                                    let _e3687_ = phi_8733_;
                                                    switch bitcast<i32>(_e896_) {
                                                        case 0: {
                                                            phi_8744_ = vec4<f32>(_e3565_.member_5_, _e878_.y, _e878_.z, _e878_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_8744_ = vec4<f32>(_e878_.x, _e3565_.member_5_, _e878_.z, _e878_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_8744_ = vec4<f32>(_e878_.x, _e878_.y, _e3565_.member_5_, _e878_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_8744_ = vec4<f32>(_e878_.x, _e878_.y, _e878_.z, _e3565_.member_5_);
                                                            break;
                                                        }
                                                    }
                                                    let _e3710_ = phi_8744_;
                                                    switch bitcast<i32>(_e896_) {
                                                        case 0: {
                                                            phi_8755_ = vec4<f32>(_e3565_.member_6_, _e874_.y, _e874_.z, _e874_.w);
                                                            break;
                                                        }
                                                        case 1: {
                                                            phi_8755_ = vec4<f32>(_e874_.x, _e3565_.member_6_, _e874_.z, _e874_.w);
                                                            break;
                                                        }
                                                        case 2: {
                                                            phi_8755_ = vec4<f32>(_e874_.x, _e874_.y, _e3565_.member_6_, _e874_.w);
                                                            break;
                                                        }
                                                        default: {
                                                            phi_8755_ = vec4<f32>(_e874_.x, _e874_.y, _e874_.z, _e3565_.member_6_);
                                                            break;
                                                        }
                                                    }
                                                    let _e3733_ = phi_8755_;
                                                    phi_10756_ = _e2737_;
                                                    phi_8756_ = _e3618_;
                                                    phi_8757_ = _e3595_;
                                                    phi_8758_ = _e3733_;
                                                    phi_8759_ = _e3710_;
                                                    phi_8760_ = _e3687_;
                                                    phi_8761_ = _e3664_;
                                                    phi_8762_ = _e3641_;
                                                }
                                                let _e3735_ = phi_10756_;
                                                let _e3737_ = phi_8756_;
                                                let _e3739_ = phi_8757_;
                                                let _e3741_ = phi_8758_;
                                                let _e3743_ = phi_8759_;
                                                let _e3745_ = phi_8760_;
                                                let _e3747_ = phi_8761_;
                                                let _e3749_ = phi_8762_;
                                                phi_10755_ = _e3735_;
                                                phi_1545_ = _e3737_;
                                                phi_1548_ = _e2537_;
                                                phi_1550_ = _e3739_;
                                                phi_1552_ = _e2514_;
                                                phi_1554_ = _e3741_;
                                                phi_1556_ = _e2652_;
                                                phi_1558_ = _e3743_;
                                                phi_1560_ = _e2629_;
                                                phi_1562_ = _e3745_;
                                                phi_1564_ = _e2606_;
                                                phi_1566_ = _e3747_;
                                                phi_1568_ = _e2583_;
                                                phi_1570_ = _e3749_;
                                                phi_1572_ = _e2560_;
                                                phi_1574_ = (_e894_ + 1u);
                                            } else {
                                                phi_10755_ = _e864_;
                                                phi_1545_ = vec4<f32>();
                                                phi_1548_ = vec4<f32>();
                                                phi_1550_ = vec4<f32>();
                                                phi_1552_ = vec4<f32>();
                                                phi_1554_ = vec4<f32>();
                                                phi_1556_ = vec4<f32>();
                                                phi_1558_ = vec4<f32>();
                                                phi_1560_ = vec4<f32>();
                                                phi_1562_ = vec4<f32>();
                                                phi_1564_ = vec4<f32>();
                                                phi_1566_ = vec4<f32>();
                                                phi_1568_ = vec4<f32>();
                                                phi_1570_ = vec4<f32>();
                                                phi_1572_ = vec4<f32>();
                                                phi_1574_ = u32();
                                            }
                                            let _e3752_ = phi_10755_;
                                            let _e3754_ = phi_1545_;
                                            let _e3756_ = phi_1548_;
                                            let _e3758_ = phi_1550_;
                                            let _e3760_ = phi_1552_;
                                            let _e3762_ = phi_1554_;
                                            let _e3764_ = phi_1556_;
                                            let _e3766_ = phi_1558_;
                                            let _e3768_ = phi_1560_;
                                            let _e3770_ = phi_1562_;
                                            let _e3772_ = phi_1564_;
                                            let _e3774_ = phi_1566_;
                                            let _e3776_ = phi_1568_;
                                            let _e3778_ = phi_1570_;
                                            let _e3780_ = phi_1572_;
                                            let _e3782_ = phi_1574_;
                                            phi_10105_ = _e3752_;
                                            phi_1544_ = _e3754_;
                                            phi_1547_ = _e3756_;
                                            phi_1549_ = _e3758_;
                                            phi_1551_ = _e3760_;
                                            phi_1553_ = _e3762_;
                                            phi_1555_ = _e3764_;
                                            phi_1557_ = _e3766_;
                                            phi_1559_ = _e3768_;
                                            phi_1561_ = _e3770_;
                                            phi_1563_ = _e3772_;
                                            phi_1565_ = _e3774_;
                                            phi_1567_ = _e3776_;
                                            phi_1569_ = _e3778_;
                                            phi_1571_ = _e3780_;
                                            phi_1573_ = _e3782_;
                                            phi_10754_ = _e3752_;
                                            if !(_e895_) {
                                                break;
                                            }
                                        }
                                        let _e3785_ = phi_10754_;
                                        phi_11017_ = _e3785_;
                                        if _e3785_ {
                                            break;
                                        }
                                        if _e385_ {
                                            let _e3786_ = (_e807_ < _e129_);
                                            if _e3786_ {
                                                if _e3786_ {
                                                } else {
                                                    phi_11017_ = true;
                                                    break;
                                                }
                                                let _e3790_ = local_4_;
                                                y_s_outputs.member[_e807_] = _e3790_;
                                            }
                                            let _e3791_ = (_e807_ < _e131_);
                                            if _e3791_ {
                                                if _e3791_ {
                                                } else {
                                                    phi_11017_ = true;
                                                    break;
                                                }
                                                let _e3795_ = local_5_;
                                                e_outputs.member[_e807_] = _e3795_;
                                            }
                                            if _e158_ {
                                            } else {
                                                let _e3796_ = (_e807_ + 1u);
                                                let _e3797_ = (_e3796_ < _e129_);
                                                if _e3797_ {
                                                    if _e3797_ {
                                                    } else {
                                                        phi_11017_ = true;
                                                        break;
                                                    }
                                                    let _e3801_ = local_6_;
                                                    y_s_outputs.member[_e3796_] = _e3801_;
                                                }
                                                let _e3802_ = (_e3796_ < _e131_);
                                                if _e3802_ {
                                                    if _e3802_ {
                                                    } else {
                                                        phi_11017_ = true;
                                                        break;
                                                    }
                                                    let _e3806_ = local_7_;
                                                    e_outputs.member[_e3796_] = _e3806_;
                                                }
                                            }
                                        }
                                        phi_11018_ = _e3785_;
                                        let _e4865_ = local_48_;
                                        phi_590_ = _e4865_;
                                        let _e4868_ = local_49_;
                                        phi_593_ = _e4868_;
                                        let _e4871_ = local_50_;
                                        phi_595_ = _e4871_;
                                        let _e4874_ = local_51_;
                                        phi_597_ = _e4874_;
                                        let _e4877_ = local_52_;
                                        phi_599_ = _e4877_;
                                        let _e4880_ = local_53_;
                                        phi_601_ = _e4880_;
                                        let _e4883_ = local_54_;
                                        phi_603_ = _e4883_;
                                        let _e4886_ = local_55_;
                                        phi_605_ = _e4886_;
                                        let _e4889_ = local_56_;
                                        phi_607_ = _e4889_;
                                        let _e4892_ = local_57_;
                                        phi_609_ = _e4892_;
                                        phi_611_ = (_e381_ + 1u);
                                    } else {
                                        phi_11018_ = _e359_;
                                        phi_590_ = vec4<f32>();
                                        phi_593_ = vec4<f32>();
                                        phi_595_ = vec4<f32>();
                                        phi_597_ = vec4<f32>();
                                        phi_599_ = vec4<f32>();
                                        phi_601_ = vec4<f32>();
                                        phi_603_ = vec4<f32>();
                                        phi_605_ = vec4<f32>();
                                        phi_607_ = vec4<f32>();
                                        phi_609_ = vec4<f32>();
                                        phi_611_ = u32();
                                    }
                                    let _e3809_ = phi_11018_;
                                    let _e3811_ = phi_590_;
                                    let _e3813_ = phi_593_;
                                    let _e3815_ = phi_595_;
                                    let _e3817_ = phi_597_;
                                    let _e3819_ = phi_599_;
                                    let _e3821_ = phi_601_;
                                    let _e3823_ = phi_603_;
                                    let _e3825_ = phi_605_;
                                    let _e3827_ = phi_607_;
                                    let _e3829_ = phi_609_;
                                    let _e3831_ = phi_611_;
                                    phi_10212_ = _e3809_;
                                    phi_589_ = _e3811_;
                                    phi_592_ = _e3813_;
                                    phi_594_ = _e3815_;
                                    phi_596_ = _e3817_;
                                    phi_598_ = _e3819_;
                                    phi_600_ = _e3821_;
                                    phi_602_ = _e3823_;
                                    phi_604_ = _e3825_;
                                    phi_606_ = _e3827_;
                                    phi_608_ = _e3829_;
                                    phi_610_ = _e3831_;
                                    phi_11017_ = _e3809_;
                                    if !(_e382_) {
                                        break;
                                    }
                                }
                                let _e3834_ = phi_11017_;
                                if _e3834_ {
                                    break;
                                }
                                if (_e133_ == 0u) {
                                    let _e3837_ = (_e271_ + (_e286_ * 10u));
                                    let _e3839_ = local_8_;
                                    let _e3841_ = bitcast<u32>(_e3839_.x);
                                    let _e3842_ = (_e3841_ & 2139095040u);
                                    if (_e3842_ == 2139095040u) {
                                        phi_8830_ = true;
                                    } else {
                                        phi_8830_ = (_e3842_ == 0u);
                                    }
                                    let _e3846_ = phi_8830_;
                                    let _e3850_ = local_9_;
                                    let _e3852_ = bitcast<u32>(_e3850_.y);
                                    let _e3853_ = (_e3852_ & 2139095040u);
                                    if (_e3853_ == 2139095040u) {
                                        phi_8847_ = true;
                                    } else {
                                        phi_8847_ = (_e3853_ == 0u);
                                    }
                                    let _e3857_ = phi_8847_;
                                    let _e3861_ = local_10_;
                                    let _e3863_ = bitcast<u32>(_e3861_.z);
                                    let _e3864_ = (_e3863_ & 2139095040u);
                                    if (_e3864_ == 2139095040u) {
                                        phi_8864_ = true;
                                    } else {
                                        phi_8864_ = (_e3864_ == 0u);
                                    }
                                    let _e3868_ = phi_8864_;
                                    let _e3872_ = local_11_;
                                    let _e3874_ = bitcast<u32>(_e3872_.w);
                                    let _e3875_ = (_e3874_ & 2139095040u);
                                    if (_e3875_ == 2139095040u) {
                                        phi_8881_ = true;
                                    } else {
                                        phi_8881_ = (_e3875_ == 0u);
                                    }
                                    let _e3879_ = phi_8881_;
                                    let _e3883_ = (_e3837_ < _e127_);
                                    if _e3883_ {
                                        if _e3883_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e3837_] = vec4<f32>(bitcast<f32>(select(_e3841_, 0u, _e3846_)), bitcast<f32>(select(_e3852_, 0u, _e3857_)), bitcast<f32>(select(_e3863_, 0u, _e3868_)), bitcast<f32>(select(_e3874_, 0u, _e3879_)));
                                    }
                                    let _e3886_ = (_e3837_ + 1u);
                                    let _e3888_ = local_12_;
                                    let _e3890_ = bitcast<u32>(_e3888_.x);
                                    let _e3891_ = (_e3890_ & 2139095040u);
                                    if (_e3891_ == 2139095040u) {
                                        phi_8910_ = true;
                                    } else {
                                        phi_8910_ = (_e3891_ == 0u);
                                    }
                                    let _e3895_ = phi_8910_;
                                    let _e3899_ = local_13_;
                                    let _e3901_ = bitcast<u32>(_e3899_.y);
                                    let _e3902_ = (_e3901_ & 2139095040u);
                                    if (_e3902_ == 2139095040u) {
                                        phi_8927_ = true;
                                    } else {
                                        phi_8927_ = (_e3902_ == 0u);
                                    }
                                    let _e3906_ = phi_8927_;
                                    let _e3910_ = local_14_;
                                    let _e3912_ = bitcast<u32>(_e3910_.z);
                                    let _e3913_ = (_e3912_ & 2139095040u);
                                    if (_e3913_ == 2139095040u) {
                                        phi_8944_ = true;
                                    } else {
                                        phi_8944_ = (_e3913_ == 0u);
                                    }
                                    let _e3917_ = phi_8944_;
                                    let _e3921_ = local_15_;
                                    let _e3923_ = bitcast<u32>(_e3921_.w);
                                    let _e3924_ = (_e3923_ & 2139095040u);
                                    if (_e3924_ == 2139095040u) {
                                        phi_8961_ = true;
                                    } else {
                                        phi_8961_ = (_e3924_ == 0u);
                                    }
                                    let _e3928_ = phi_8961_;
                                    let _e3932_ = (_e3886_ < _e127_);
                                    if _e3932_ {
                                        if _e3932_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e3886_] = vec4<f32>(bitcast<f32>(select(_e3890_, 0u, _e3895_)), bitcast<f32>(select(_e3901_, 0u, _e3906_)), bitcast<f32>(select(_e3912_, 0u, _e3917_)), bitcast<f32>(select(_e3923_, 0u, _e3928_)));
                                    }
                                    let _e3935_ = (_e3837_ + 2u);
                                    let _e3937_ = local_16_;
                                    let _e3939_ = bitcast<u32>(_e3937_.x);
                                    let _e3940_ = (_e3939_ & 2139095040u);
                                    if (_e3940_ == 2139095040u) {
                                        phi_8990_ = true;
                                    } else {
                                        phi_8990_ = (_e3940_ == 0u);
                                    }
                                    let _e3944_ = phi_8990_;
                                    let _e3948_ = local_17_;
                                    let _e3950_ = bitcast<u32>(_e3948_.y);
                                    let _e3951_ = (_e3950_ & 2139095040u);
                                    if (_e3951_ == 2139095040u) {
                                        phi_9007_ = true;
                                    } else {
                                        phi_9007_ = (_e3951_ == 0u);
                                    }
                                    let _e3955_ = phi_9007_;
                                    let _e3959_ = local_18_;
                                    let _e3961_ = bitcast<u32>(_e3959_.z);
                                    let _e3962_ = (_e3961_ & 2139095040u);
                                    if (_e3962_ == 2139095040u) {
                                        phi_9024_ = true;
                                    } else {
                                        phi_9024_ = (_e3962_ == 0u);
                                    }
                                    let _e3966_ = phi_9024_;
                                    let _e3970_ = local_19_;
                                    let _e3972_ = bitcast<u32>(_e3970_.w);
                                    let _e3973_ = (_e3972_ & 2139095040u);
                                    if (_e3973_ == 2139095040u) {
                                        phi_9041_ = true;
                                    } else {
                                        phi_9041_ = (_e3973_ == 0u);
                                    }
                                    let _e3977_ = phi_9041_;
                                    let _e3981_ = (_e3935_ < _e127_);
                                    if _e3981_ {
                                        if _e3981_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e3935_] = vec4<f32>(bitcast<f32>(select(_e3939_, 0u, _e3944_)), bitcast<f32>(select(_e3950_, 0u, _e3955_)), bitcast<f32>(select(_e3961_, 0u, _e3966_)), bitcast<f32>(select(_e3972_, 0u, _e3977_)));
                                    }
                                    let _e3984_ = (_e3837_ + 3u);
                                    let _e3986_ = local_20_;
                                    let _e3988_ = bitcast<u32>(_e3986_.x);
                                    let _e3989_ = (_e3988_ & 2139095040u);
                                    if (_e3989_ == 2139095040u) {
                                        phi_9070_ = true;
                                    } else {
                                        phi_9070_ = (_e3989_ == 0u);
                                    }
                                    let _e3993_ = phi_9070_;
                                    let _e3997_ = local_21_;
                                    let _e3999_ = bitcast<u32>(_e3997_.y);
                                    let _e4000_ = (_e3999_ & 2139095040u);
                                    if (_e4000_ == 2139095040u) {
                                        phi_9087_ = true;
                                    } else {
                                        phi_9087_ = (_e4000_ == 0u);
                                    }
                                    let _e4004_ = phi_9087_;
                                    let _e4008_ = local_22_;
                                    let _e4010_ = bitcast<u32>(_e4008_.z);
                                    let _e4011_ = (_e4010_ & 2139095040u);
                                    if (_e4011_ == 2139095040u) {
                                        phi_9104_ = true;
                                    } else {
                                        phi_9104_ = (_e4011_ == 0u);
                                    }
                                    let _e4015_ = phi_9104_;
                                    let _e4019_ = local_23_;
                                    let _e4021_ = bitcast<u32>(_e4019_.w);
                                    let _e4022_ = (_e4021_ & 2139095040u);
                                    if (_e4022_ == 2139095040u) {
                                        phi_9121_ = true;
                                    } else {
                                        phi_9121_ = (_e4022_ == 0u);
                                    }
                                    let _e4026_ = phi_9121_;
                                    let _e4030_ = (_e3984_ < _e127_);
                                    if _e4030_ {
                                        if _e4030_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e3984_] = vec4<f32>(bitcast<f32>(select(_e3988_, 0u, _e3993_)), bitcast<f32>(select(_e3999_, 0u, _e4004_)), bitcast<f32>(select(_e4010_, 0u, _e4015_)), bitcast<f32>(select(_e4021_, 0u, _e4026_)));
                                    }
                                    let _e4033_ = (_e3837_ + 4u);
                                    let _e4035_ = local_24_;
                                    let _e4037_ = bitcast<u32>(_e4035_.x);
                                    let _e4038_ = (_e4037_ & 2139095040u);
                                    if (_e4038_ == 2139095040u) {
                                        phi_9150_ = true;
                                    } else {
                                        phi_9150_ = (_e4038_ == 0u);
                                    }
                                    let _e4042_ = phi_9150_;
                                    let _e4046_ = local_25_;
                                    let _e4048_ = bitcast<u32>(_e4046_.y);
                                    let _e4049_ = (_e4048_ & 2139095040u);
                                    if (_e4049_ == 2139095040u) {
                                        phi_9167_ = true;
                                    } else {
                                        phi_9167_ = (_e4049_ == 0u);
                                    }
                                    let _e4053_ = phi_9167_;
                                    let _e4057_ = local_26_;
                                    let _e4059_ = bitcast<u32>(_e4057_.z);
                                    let _e4060_ = (_e4059_ & 2139095040u);
                                    if (_e4060_ == 2139095040u) {
                                        phi_9184_ = true;
                                    } else {
                                        phi_9184_ = (_e4060_ == 0u);
                                    }
                                    let _e4064_ = phi_9184_;
                                    let _e4068_ = local_27_;
                                    let _e4070_ = bitcast<u32>(_e4068_.w);
                                    let _e4071_ = (_e4070_ & 2139095040u);
                                    if (_e4071_ == 2139095040u) {
                                        phi_9201_ = true;
                                    } else {
                                        phi_9201_ = (_e4071_ == 0u);
                                    }
                                    let _e4075_ = phi_9201_;
                                    let _e4079_ = (_e4033_ < _e127_);
                                    if _e4079_ {
                                        if _e4079_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e4033_] = vec4<f32>(bitcast<f32>(select(_e4037_, 0u, _e4042_)), bitcast<f32>(select(_e4048_, 0u, _e4053_)), bitcast<f32>(select(_e4059_, 0u, _e4064_)), bitcast<f32>(select(_e4070_, 0u, _e4075_)));
                                    }
                                    let _e4082_ = (_e3837_ + 5u);
                                    let _e4084_ = local_28_;
                                    let _e4086_ = bitcast<u32>(_e4084_.x);
                                    let _e4087_ = (_e4086_ & 2139095040u);
                                    if (_e4087_ == 2139095040u) {
                                        phi_9230_ = true;
                                    } else {
                                        phi_9230_ = (_e4087_ == 0u);
                                    }
                                    let _e4091_ = phi_9230_;
                                    let _e4095_ = local_29_;
                                    let _e4097_ = bitcast<u32>(_e4095_.y);
                                    let _e4098_ = (_e4097_ & 2139095040u);
                                    if (_e4098_ == 2139095040u) {
                                        phi_9247_ = true;
                                    } else {
                                        phi_9247_ = (_e4098_ == 0u);
                                    }
                                    let _e4102_ = phi_9247_;
                                    let _e4106_ = local_30_;
                                    let _e4108_ = bitcast<u32>(_e4106_.z);
                                    let _e4109_ = (_e4108_ & 2139095040u);
                                    if (_e4109_ == 2139095040u) {
                                        phi_9264_ = true;
                                    } else {
                                        phi_9264_ = (_e4109_ == 0u);
                                    }
                                    let _e4113_ = phi_9264_;
                                    let _e4117_ = local_31_;
                                    let _e4119_ = bitcast<u32>(_e4117_.w);
                                    let _e4120_ = (_e4119_ & 2139095040u);
                                    if (_e4120_ == 2139095040u) {
                                        phi_9281_ = true;
                                    } else {
                                        phi_9281_ = (_e4120_ == 0u);
                                    }
                                    let _e4124_ = phi_9281_;
                                    let _e4128_ = (_e4082_ < _e127_);
                                    if _e4128_ {
                                        if _e4128_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e4082_] = vec4<f32>(bitcast<f32>(select(_e4086_, 0u, _e4091_)), bitcast<f32>(select(_e4097_, 0u, _e4102_)), bitcast<f32>(select(_e4108_, 0u, _e4113_)), bitcast<f32>(select(_e4119_, 0u, _e4124_)));
                                    }
                                    let _e4131_ = (_e3837_ + 6u);
                                    let _e4133_ = local_32_;
                                    let _e4135_ = bitcast<u32>(_e4133_.x);
                                    let _e4136_ = (_e4135_ & 2139095040u);
                                    if (_e4136_ == 2139095040u) {
                                        phi_9310_ = true;
                                    } else {
                                        phi_9310_ = (_e4136_ == 0u);
                                    }
                                    let _e4140_ = phi_9310_;
                                    let _e4144_ = local_33_;
                                    let _e4146_ = bitcast<u32>(_e4144_.y);
                                    let _e4147_ = (_e4146_ & 2139095040u);
                                    if (_e4147_ == 2139095040u) {
                                        phi_9327_ = true;
                                    } else {
                                        phi_9327_ = (_e4147_ == 0u);
                                    }
                                    let _e4151_ = phi_9327_;
                                    let _e4155_ = local_34_;
                                    let _e4157_ = bitcast<u32>(_e4155_.z);
                                    let _e4158_ = (_e4157_ & 2139095040u);
                                    if (_e4158_ == 2139095040u) {
                                        phi_9344_ = true;
                                    } else {
                                        phi_9344_ = (_e4158_ == 0u);
                                    }
                                    let _e4162_ = phi_9344_;
                                    let _e4166_ = local_35_;
                                    let _e4168_ = bitcast<u32>(_e4166_.w);
                                    let _e4169_ = (_e4168_ & 2139095040u);
                                    if (_e4169_ == 2139095040u) {
                                        phi_9361_ = true;
                                    } else {
                                        phi_9361_ = (_e4169_ == 0u);
                                    }
                                    let _e4173_ = phi_9361_;
                                    let _e4177_ = (_e4131_ < _e127_);
                                    if _e4177_ {
                                        if _e4177_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e4131_] = vec4<f32>(bitcast<f32>(select(_e4135_, 0u, _e4140_)), bitcast<f32>(select(_e4146_, 0u, _e4151_)), bitcast<f32>(select(_e4157_, 0u, _e4162_)), bitcast<f32>(select(_e4168_, 0u, _e4173_)));
                                    }
                                    let _e4180_ = (_e3837_ + 7u);
                                    let _e4182_ = local_36_;
                                    let _e4184_ = bitcast<u32>(_e4182_.x);
                                    let _e4185_ = (_e4184_ & 2139095040u);
                                    if (_e4185_ == 2139095040u) {
                                        phi_9390_ = true;
                                    } else {
                                        phi_9390_ = (_e4185_ == 0u);
                                    }
                                    let _e4189_ = phi_9390_;
                                    let _e4193_ = local_37_;
                                    let _e4195_ = bitcast<u32>(_e4193_.y);
                                    let _e4196_ = (_e4195_ & 2139095040u);
                                    if (_e4196_ == 2139095040u) {
                                        phi_9407_ = true;
                                    } else {
                                        phi_9407_ = (_e4196_ == 0u);
                                    }
                                    let _e4200_ = phi_9407_;
                                    let _e4204_ = local_38_;
                                    let _e4206_ = bitcast<u32>(_e4204_.z);
                                    let _e4207_ = (_e4206_ & 2139095040u);
                                    if (_e4207_ == 2139095040u) {
                                        phi_9424_ = true;
                                    } else {
                                        phi_9424_ = (_e4207_ == 0u);
                                    }
                                    let _e4211_ = phi_9424_;
                                    let _e4215_ = local_39_;
                                    let _e4217_ = bitcast<u32>(_e4215_.w);
                                    let _e4218_ = (_e4217_ & 2139095040u);
                                    if (_e4218_ == 2139095040u) {
                                        phi_9441_ = true;
                                    } else {
                                        phi_9441_ = (_e4218_ == 0u);
                                    }
                                    let _e4222_ = phi_9441_;
                                    let _e4226_ = (_e4180_ < _e127_);
                                    if _e4226_ {
                                        if _e4226_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e4180_] = vec4<f32>(bitcast<f32>(select(_e4184_, 0u, _e4189_)), bitcast<f32>(select(_e4195_, 0u, _e4200_)), bitcast<f32>(select(_e4206_, 0u, _e4211_)), bitcast<f32>(select(_e4217_, 0u, _e4222_)));
                                    }
                                    let _e4229_ = (_e3837_ + 8u);
                                    let _e4231_ = local_40_;
                                    let _e4233_ = bitcast<u32>(_e4231_.x);
                                    let _e4234_ = (_e4233_ & 2139095040u);
                                    if (_e4234_ == 2139095040u) {
                                        phi_9470_ = true;
                                    } else {
                                        phi_9470_ = (_e4234_ == 0u);
                                    }
                                    let _e4238_ = phi_9470_;
                                    let _e4242_ = local_41_;
                                    let _e4244_ = bitcast<u32>(_e4242_.y);
                                    let _e4245_ = (_e4244_ & 2139095040u);
                                    if (_e4245_ == 2139095040u) {
                                        phi_9487_ = true;
                                    } else {
                                        phi_9487_ = (_e4245_ == 0u);
                                    }
                                    let _e4249_ = phi_9487_;
                                    let _e4253_ = local_42_;
                                    let _e4255_ = bitcast<u32>(_e4253_.z);
                                    let _e4256_ = (_e4255_ & 2139095040u);
                                    if (_e4256_ == 2139095040u) {
                                        phi_9504_ = true;
                                    } else {
                                        phi_9504_ = (_e4256_ == 0u);
                                    }
                                    let _e4260_ = phi_9504_;
                                    let _e4264_ = local_43_;
                                    let _e4266_ = bitcast<u32>(_e4264_.w);
                                    let _e4267_ = (_e4266_ & 2139095040u);
                                    if (_e4267_ == 2139095040u) {
                                        phi_9521_ = true;
                                    } else {
                                        phi_9521_ = (_e4267_ == 0u);
                                    }
                                    let _e4271_ = phi_9521_;
                                    let _e4275_ = (_e4229_ < _e127_);
                                    if _e4275_ {
                                        if _e4275_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e4229_] = vec4<f32>(bitcast<f32>(select(_e4233_, 0u, _e4238_)), bitcast<f32>(select(_e4244_, 0u, _e4249_)), bitcast<f32>(select(_e4255_, 0u, _e4260_)), bitcast<f32>(select(_e4266_, 0u, _e4271_)));
                                    }
                                    let _e4278_ = (_e3837_ + 9u);
                                    let _e4280_ = local_44_;
                                    let _e4282_ = bitcast<u32>(_e4280_.x);
                                    let _e4283_ = (_e4282_ & 2139095040u);
                                    if (_e4283_ == 2139095040u) {
                                        phi_9550_ = true;
                                    } else {
                                        phi_9550_ = (_e4283_ == 0u);
                                    }
                                    let _e4287_ = phi_9550_;
                                    let _e4291_ = local_45_;
                                    let _e4293_ = bitcast<u32>(_e4291_.y);
                                    let _e4294_ = (_e4293_ & 2139095040u);
                                    if (_e4294_ == 2139095040u) {
                                        phi_9567_ = true;
                                    } else {
                                        phi_9567_ = (_e4294_ == 0u);
                                    }
                                    let _e4298_ = phi_9567_;
                                    let _e4302_ = local_46_;
                                    let _e4304_ = bitcast<u32>(_e4302_.z);
                                    let _e4305_ = (_e4304_ & 2139095040u);
                                    if (_e4305_ == 2139095040u) {
                                        phi_9584_ = true;
                                    } else {
                                        phi_9584_ = (_e4305_ == 0u);
                                    }
                                    let _e4309_ = phi_9584_;
                                    let _e4313_ = local_47_;
                                    let _e4315_ = bitcast<u32>(_e4313_.w);
                                    let _e4316_ = (_e4315_ & 2139095040u);
                                    if (_e4316_ == 2139095040u) {
                                        phi_9601_ = true;
                                    } else {
                                        phi_9601_ = (_e4316_ == 0u);
                                    }
                                    let _e4320_ = phi_9601_;
                                    let _e4324_ = (_e4278_ < _e127_);
                                    if _e4324_ {
                                        if _e4324_ {
                                        } else {
                                            break;
                                        }
                                        tile_checkpoints.member[_e4278_] = vec4<f32>(bitcast<f32>(select(_e4282_, 0u, _e4287_)), bitcast<f32>(select(_e4293_, 0u, _e4298_)), bitcast<f32>(select(_e4304_, 0u, _e4309_)), bitcast<f32>(select(_e4315_, 0u, _e4320_)));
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
fn strip_ds_fwd_256(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>) {
    wg_id_1_ = wg_id;
    local_id_1_ = local_id;
    function_();
    return;
}
