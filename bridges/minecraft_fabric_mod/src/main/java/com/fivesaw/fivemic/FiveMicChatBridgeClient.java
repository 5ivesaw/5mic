package com.fivesaw.fivemic;

import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.message.v1.ClientSendMessageEvents;
import net.minecraft.client.MinecraftClient;
import net.minecraft.text.Text;

import java.net.DatagramPacket;
import java.net.DatagramSocket;
import java.net.InetAddress;
import java.nio.charset.StandardCharsets;

/**
 * FiveMicChatBridgeClient — 30-line Client-Side Fabric Mod for Minecraft Simple Voice Chat.
 *
 * Intercepts any outgoing chat message starting with ".m " (e.g., ".m hello im human"),
 * cancels the public server packet so nothing appears in public text chat, and fires the
 * phrase over localhost UDP (127.0.0.1:9999) to the 5mic Frankenstein engine!
 */
public class FiveMicChatBridgeClient implements ClientModInitializer {
    private static final String PREFIX = ".m ";
    private static final String UDP_HOST = "127.0.0.1";
    private static final int UDP_PORT = 9999;

    @Override
    public void onInitializeClient() {
        ClientSendMessageEvents.ALLOW_CHAT.register((message) -> {
            if (message != null && message.startsWith(PREFIX)) {
                String mimicPhrase = message.substring(PREFIX.length()).trim();
                if (!mimicPhrase.isEmpty()) {
                    sendUdpToFiveMic(mimicPhrase);
                    MinecraftClient client = MinecraftClient.getInstance();
                    if (client.player != null) {
                        client.player.sendMessage(
                            Text.literal("§b[5mic]§7 Transmitting: §f\"" + mimicPhrase + "\""),
                            true
                        );
                    }
                }
                return false; // Cancel public server chat packet!
            }
            return true;
        });
    }

    private void sendUdpToFiveMic(String text) {
        new Thread(() -> {
            try (DatagramSocket socket = new DatagramSocket()) {
                String json = "{\"text\":\"" + text.replace("\"", "\\\"") + "\"}";
                byte[] buf = json.getBytes(StandardCharsets.UTF_8);
                InetAddress addr = InetAddress.getByName(UDP_HOST);
                DatagramPacket packet = new DatagramPacket(buf, buf.length, addr, UDP_PORT);
                socket.send(packet);
            } catch (Exception ignored) {
            }
        }, "5mic-UDP-Sender").start();
    }
}
